"""
Turn a parsed FF9 model (+ textures + animations) into a riplib.model.Model (to_model), which
riplib.export writes as a skinned, animated glTF (.gltf + .bin using the PNG textures next to
it), a static .glb preview with the textures inside, COLLADA and Wavefront OBJ in the same
bind pose.
"""
import math

import numpy as np

from ff9img import SCALE, qmul
from riplib import model as rm

Q_R0 = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])        # Rx(+90)
Q_R0_INV = Q_R0 * np.array([1, -1, -1, -1])
Q_YUP = np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0])      # Rx(-90): Z-up -> Y-up
ROOT_FIX = np.array([math.cos(3 * math.pi / 4), math.sin(3 * math.pi / 4), 0.0, 0.0])  # Rx(270)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def trs(t, q):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q)
    m[:3, 3] = t
    return m


R0 = quat_to_mat(Q_R0)
YUP = np.eye(4)
YUP[:3, :3] = quat_to_mat(Q_YUP)


class Pose:
    """Per-bone local translations/rotations in the model's native frame."""

    def __init__(self, mesh, root_loc=None, quats=None):
        n = len(mesh.bones)
        self.t = np.zeros((n, 3))
        self.q = np.zeros((n, 4))
        if quats is None:
            quats = np.tile([1.0, 0, 0, 0], (n, 1))
            quats[0] = ROOT_FIX
        for b, (length, _parent) in enumerate(mesh.bones):
            loc = np.array([0.0, length * SCALE, 0.0])
            if b == 0 and root_loc is not None:
                loc = root_loc
            self.t[b] = R0 @ loc
            self.q[b] = qmul(qmul(Q_R0, quats[b]), Q_R0_INV)

    def world_matrices(self, mesh):
        n = len(mesh.bones)
        out = [None] * n

        def get(b):
            if out[b] is None:
                local = trs(self.t[b], self.q[b])
                p = mesh.bones[b][1]
                out[b] = (YUP @ local) if b == 0 or p == b or p >= n else get(p) @ local
            return out[b]

        for b in range(n):
            get(b)
        return out


def clip_keys(mesh, anim, fps):
    """Key times and local transforms for a clip. The game shows every frame for one
    tick, so a clip lasts frames/fps: the last frame is held for one tick, which makes
    looping playback (idles, walks) cycle at the game's speed and one-shots end on time."""
    t, q = animation_local(mesh, anim)
    t = np.concatenate([t, t[-1:]])
    q = np.concatenate([q, q[-1:]])
    times = np.arange(anim.frames + 1, dtype=np.float64) / fps
    return times, t, q


def animation_local(mesh, anim):
    """(F,B,3) translations and (F,B,4) rotations (w,x,y,z), native frame."""
    F, B = anim.frames, len(mesh.bones)
    q = qmul(qmul(np.broadcast_to(Q_R0, (F, B, 4)), anim.quats), np.broadcast_to(Q_R0_INV, (F, B, 4)))
    # keep quaternion signs continuous for clean interpolation
    for f in range(1, F):
        flip = np.sum(q[f] * q[f - 1], axis=-1) < 0
        q[f, flip] *= -1
    t = np.zeros((F, B, 3))
    for b, (length, _p) in enumerate(mesh.bones):
        t[:, b] = R0 @ np.array([0.0, length * SCALE, 0.0])
    t[:, 0] = anim.root_loc @ R0.T
    return t, q


# --------------------------------------------------------------------------- geometry

def build_geometry(mesh, textures, bind_mats):
    """Flatten the model into per-material primitives with bind-pose positions."""
    prims = {}   # material key -> dict(verts=[], index map, tris=[])
    normal_acc = {}
    faces_seen = {}   # frozenset of (group, vertex) -> times seen

    def prim_for(mat):
        if mat not in prims:
            prims[mat] = dict(keys={}, pos=[], uv=[], joint=[], nkey=[], tris=[])
        return prims[mat]

    for gi, g in enumerate(mesh.groups):
        P = g["positions"] * SCALE
        world = np.empty_like(P)
        for i in range(len(P)):
            b = g["vbone"][i]
            m = bind_mats[b] if b < len(bind_mats) else bind_mats[0]
            world[i] = m[:3, :3] @ P[i] + m[:3, 3]
        g["_world"] = world
        for verts, uvs, mat, _col in g["faces"]:
            tex = None
            if mat >= 0 and textures and mat < len(textures) and textures[mat] is not None:
                tex = textures[mat]
            key_mat = mat if tex is not None else -1
            pr = prim_for(key_mat)
            if len(verts) == 4:
                order = [(0, 2, 3), (0, 3, 1)]
            else:
                order = [(0, 2, 1)]
            for tri in order:
                # Double-sided surfaces are stored as a second face over the same vertices
                # with reversed winding. Importers (Blender) drop a face whose vertex set
                # repeats an earlier one, and the two normals would cancel, so each repeat
                # gets its own copy of the vertices ("side").
                fkey = frozenset((gi, verts[c]) for c in tri)
                side = faces_seen.get(fkey, 0)
                faces_seen[fkey] = side + 1
                idx = []
                for c in tri:
                    vi = verts[c]
                    if tex is not None:
                        u, v = g["uvs"][uvs[c]]
                        uv = ((u - tex.u_off) / tex.width, (v - tex.v_off) / tex.height)
                    else:
                        uv = (0.0, 0.0)
                    k = (gi, vi, uv, side)
                    if k not in pr["keys"]:
                        pr["keys"][k] = len(pr["pos"])
                        pr["pos"].append(world[vi])
                        pr["uv"].append(uv)
                        b = int(g["vbone"][vi])
                        pr["joint"].append(b if b < len(bind_mats) else 0)
                        pr["nkey"].append((gi, vi, side))
                    idx.append(pr["keys"][k])
                pr["tris"].append(idx)
                a, b_, c_ = (world[verts[t]] for t in tri)
                n = np.cross(b_ - a, c_ - a)
                for t in tri:
                    nk = (gi, verts[t], side)
                    normal_acc[nk] = normal_acc.get(nk, 0) + n

    out = []
    for mat in sorted(prims):
        pr = prims[mat]
        if not pr["tris"]:
            continue
        nrm = np.array([normal_acc[k] for k in pr["nkey"]], dtype=np.float64)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(ln > 1e-12, nrm / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
        out.append(dict(material=mat,
                        pos=np.array(pr["pos"], np.float32),
                        uv=np.array(pr["uv"], np.float32),
                        nrm=nrm.astype(np.float32),
                        joint=np.array(pr["joint"], np.uint16),
                        tris=np.array(pr["tris"], np.uint32)))
    return out


# --------------------------------------------------------------------------- riplib model

def to_model(name, mesh, prims, textures, bind_pose, bind_mats, anims, extras=None, static=False):
    """The riplib.model.Model of a skinned model posed in bind_pose (riplib.export writes it
    as .gltf, .dae, .obj). Textures are the <name>_texNN.png files. The PS1 renders these models
    without lighting: textures are shown as-is (every polygon's colour is the neutral
    128,128,128 that leaves the texture unchanged), so materials are unlit. static: just the
    mesh in its bind pose, without skeleton, skin or animations (the preview .glb)."""
    m = rm.Model(name, source="Final Fantasy IX (PS1)", generator="ff9rip", extras=extras)
    nb = len(mesh.bones)
    # The Z-up -> Y-up turn is baked into the root bones rather than put on the parent
    # node: Blender's importer turns a rotated non-joint parent into the armature object
    # and then misreads the root bone's animation against it (the clip no longer starts at
    # the rest pose, so moving the mesh apart from the armature warps it).
    roots = {b for b, (_l, p) in enumerate(mesh.bones) if b == 0 or p == b or p >= nb}

    def to_yup(b, t, q):
        """Local translation (..., 3) and rotation (..., 4 as w,x,y,z) of bone b, with the
        Y-up turn applied if b is a root bone."""
        if b not in roots:
            return t, q
        return t @ YUP[:3, :3].T, qmul(np.broadcast_to(Q_YUP, np.shape(q)), q)

    ts, qs = [], []
    for b in range(nb):
        t, q = to_yup(b, np.asarray(bind_pose.t[b], float), np.asarray(bind_pose.q[b], float))
        ts.append(t)
        qs.append(q[[1, 2, 3, 0]])
    parents = [-1 if b in roots else p for b, (_l, p) in enumerate(mesh.bones)]
    skin = None
    if not static:
        skin = m.add_skeleton([f"bone_{b:02d}" for b in range(nb)], parents, ts, qs,
                              inverse_bind=[np.linalg.inv(w) for w in bind_mats])
        skin.skeleton = skin.joints[0]
    mats = {}
    for prm in prims:
        k = prm["material"]
        if k in mats:
            continue
        if k >= 0:
            img = rm.Image(f"{name}_tex{k:02d}", textures[k].rgba)
            mats[k] = m.add_material(rm.Material(f"mat{k:02d}", rm.Texture(img, wrap="repeat", filter="nearest"),
                                                 alpha_mode="MASK"))
        else:
            mats[k] = m.add_material(rm.Material("untextured", color=(0.5, 0.5, 0.5, 1.0)))
    rp = [rm.Primitive(mats[p["material"]], p["pos"], p["tris"], nrm=p["nrm"],
                       uv=p["uv"] if p["material"] >= 0 else None, joint=None if static else p["joint"])
          for p in prims]
    if static:
        m.add_mesh(rm.Mesh(f"{name}_mesh", rp))
        return m
    m.add_mesh(rm.Mesh(f"{name}_mesh", rp), skin=skin)
    for a in anims:
        times, t, q = clip_keys(mesh, a["anim"], a["fps"])
        for b in roots:
            t[:, b], q[:, b] = to_yup(b, t[:, b], q[:, b])
        chans = [rm.Channel(skin.joints[0], "translation", times, t[:, 0])]
        chans += [rm.Channel(skin.joints[b], "rotation", times, q[:, b][:, [1, 2, 3, 0]]) for b in range(nb)]
        m.animations.append(rm.Animation(a["name"], chans, fps=a["fps"], frames=a["anim"].frames))
    return m
