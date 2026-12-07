"""
Turn a parsed FF9 model (+ textures + animations) into:
  - a skinned, animated glTF: .gltf + .bin using the PNG textures next to it, and a .glb
    with the textures inside
  - a Wavefront .obj/.mtl in the same bind pose, with .png textures alongside
"""
import io
import json
import math
import os
import struct

import numpy as np
from PIL import Image

from ff9img import SCALE, qmul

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


def png_bytes(rgba):
    b = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(b, "PNG", optimize=True)
    return b.getvalue()


# --------------------------------------------------------------------------- glTF

def save_gltf(path, gltf, data):
    """Write a glTF: binary .glb (one file), or .gltf (JSON) with its buffer in a .bin file
    of the same name next to it."""
    data = bytearray(data)
    while len(data) % 4:
        data.append(0)
    gltf["buffers"][0]["byteLength"] = len(data)
    if path.endswith(".gltf"):
        bin_name = os.path.splitext(os.path.basename(path))[0] + ".bin"
        gltf["buffers"][0]["uri"] = bin_name
        with open(os.path.join(os.path.dirname(path), bin_name), "wb") as f:
            f.write(data)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(gltf, f, separators=(",", ":"))
        return
    gltf["buffers"][0].pop("uri", None)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(data), 0x004E4942))
        f.write(data)


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw))
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self.view(arr.tobytes(), target), componentType=ctype,
                 count=int(arr.shape[0]), type=typ)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in flat.min(axis=0)]
            a["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


# The PS1 renders these models without lighting: textures are shown as-is (every polygon's
# colour is the neutral 128,128,128 that leaves the texture unchanged), so materials are unlit.
UNLIT = "KHR_materials_unlit"


def write_glb(path, name, mesh, prims, textures, bind_pose, bind_mats, anims, extras=None,
              embed_textures=False, static=False):
    """Skinned glTF, as .glb or .gltf (+ .bin) by the path's extension. Textures are
    referenced as the <name>_texNN.png files written next to it (write_textures), unless
    embed_textures: The Models Resource rejects glTF/FBX files with textures inside.
    static: just the mesh in its bind pose, without skeleton, skin or animations (the
    preview .glb)."""
    buf = _Buf()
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

    nodes = [dict(name=name, children=[])]
    joint_nodes = []
    for b in range(nb):
        t, q = to_yup(b, np.asarray(bind_pose.t[b], float), np.asarray(bind_pose.q[b], float))
        nodes.append(dict(name=f"bone_{b:02d}",
                          translation=[float(x) for x in t],
                          rotation=[float(x) for x in q[[1, 2, 3, 0]]]))
        joint_nodes.append(len(nodes) - 1)
    for b, (_l, p) in enumerate(mesh.bones):
        if b == 0 or p == b or p >= nb:
            nodes[0]["children"].append(joint_nodes[b])
        else:
            nodes[joint_nodes[p]].setdefault("children", []).append(joint_nodes[b])

    ibm_acc = None
    if not static:
        ibm = np.array([np.linalg.inv(m).T for m in bind_mats], np.float32)  # column-major
        ibm_acc = buf.accessor(ibm.reshape(nb, 16), 5126, "MAT4")

    images, gl_textures, materials, mat_index = [], [], [], {}
    for prm in prims:
        m = prm["material"]
        if m in mat_index:
            continue
        if m >= 0:
            if embed_textures:
                images.append(dict(name=f"{name}_tex{m:02d}", mimeType="image/png",
                                   bufferView=buf.view(png_bytes(textures[m].rgba))))
            else:
                images.append(dict(name=f"{name}_tex{m:02d}", uri=f"{name}_tex{m:02d}.png"))
            gl_textures.append(dict(sampler=0, source=len(images) - 1))
            materials.append(dict(name=f"mat{m:02d}", alphaMode="MASK", alphaCutoff=0.5,
                                  pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(gl_textures) - 1),
                                                            metallicFactor=0.0, roughnessFactor=1.0),
                                  extensions={UNLIT: {}}))
        else:
            materials.append(dict(name="untextured",
                                  pbrMetallicRoughness=dict(baseColorFactor=[0.5, 0.5, 0.5, 1.0],
                                                            metallicFactor=0.0, roughnessFactor=1.0),
                                  extensions={UNLIT: {}}))
        mat_index[m] = len(materials) - 1

    primitives = []
    for prm in prims:
        n = len(prm["pos"])
        joints = np.zeros((n, 4), np.uint16)
        joints[:, 0] = prm["joint"]
        weights = np.zeros((n, 4), np.float32)
        weights[:, 0] = 1.0
        attrs = dict(POSITION=buf.accessor(prm["pos"], 5126, "VEC3", 34962, True),
                     NORMAL=buf.accessor(prm["nrm"], 5126, "VEC3", 34962))
        if not static:
            attrs.update(JOINTS_0=buf.accessor(joints, 5123, "VEC4", 34962),
                         WEIGHTS_0=buf.accessor(weights, 5126, "VEC4", 34962))
        if prm["material"] >= 0:
            attrs["TEXCOORD_0"] = buf.accessor(prm["uv"], 5126, "VEC2", 34962)
        primitives.append(dict(attributes=attrs, material=mat_index[prm["material"]],
                               indices=buf.accessor(prm["tris"].reshape(-1), 5125, "SCALAR", 34963)))

    nodes.append(dict(name=f"{name}_mesh", mesh=0, skin=0))
    mesh_node = len(nodes) - 1

    gl_anims = []
    for a in ([] if static else anims):
        times, t, q = clip_keys(mesh, a["anim"], a["fps"])
        for b in roots:
            t[:, b], q[:, b] = to_yup(b, t[:, b], q[:, b])
        tin = buf.accessor(times.astype(np.float32), 5126, "SCALAR", None, True)
        samplers, channels = [], []
        out = buf.accessor(t[:, 0].astype(np.float32), 5126, "VEC3")
        samplers.append(dict(input=tin, output=out, interpolation="LINEAR"))
        channels.append(dict(sampler=0, target=dict(node=joint_nodes[0], path="translation")))
        for b in range(nb):
            out = buf.accessor(q[:, b][:, [1, 2, 3, 0]].astype(np.float32), 5126, "VEC4")
            samplers.append(dict(input=tin, output=out, interpolation="LINEAR"))
            channels.append(dict(sampler=len(samplers) - 1, target=dict(node=joint_nodes[b], path="rotation")))
        gl_anims.append(dict(name=a["name"], samplers=samplers, channels=channels,
                             extras=dict(fps=a["fps"], frames=a["anim"].frames)))

    gltf = dict(
        asset=dict(version="2.0", generator="ff9rip"),
        scene=0, scenes=[dict(name=name, nodes=[0, mesh_node])],
        nodes=nodes,
        meshes=[dict(name=name, primitives=primitives)],
        skins=[dict(name=f"{name}_skin", joints=joint_nodes, inverseBindMatrices=ibm_acc,
                    skeleton=joint_nodes[0])],
        materials=materials,
        bufferViews=buf.views, accessors=buf.accessors,
        buffers=[dict(byteLength=0)],
    )
    if images:
        gltf.update(images=images, textures=gl_textures,
                    samplers=[dict(magFilter=9728, minFilter=9728, wrapS=10497, wrapT=10497)])
    if gl_anims:
        gltf["animations"] = gl_anims
    if static:
        gltf.pop("skins")
        gltf.update(nodes=[dict(name=name, mesh=0)], scenes=[dict(name=name, nodes=[0])])
    gltf["extensionsUsed"] = [UNLIT]
    if extras:
        gltf["asset"]["extras"] = extras
    save_gltf(path, gltf, buf.data)


# --------------------------------------------------------------------------- OBJ

def write_obj(folder, name, prims, textures):
    obj_lines = [f"# {name} - ripped from Final Fantasy IX (PS1) with ff9rip",
                 f"mtllib {name}.mtl", f"o {name}"]
    mtl_lines = [f"# {name}"]
    written = set()
    base = 1
    for prm in prims:
        m = prm["material"]
        mname = f"mat{m:02d}" if m >= 0 else "untextured"
        for p in prm["pos"]:
            obj_lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        for uv in prm["uv"]:
            obj_lines.append(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}")
        for n in prm["nrm"]:
            obj_lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}")
        obj_lines.append(f"g {mname}")
        obj_lines.append(f"usemtl {mname}")
        for tri in prm["tris"]:
            a, b, c = (int(i) + base for i in tri)
            obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        base += len(prm["pos"])
        if mname in written:
            continue
        written.add(mname)
        # illum 0: colour only, no lighting (as on the PS1)
        mtl_lines += ["", f"newmtl {mname}", "Ka 1.000 1.000 1.000", "Kd 1.000 1.000 1.000",
                      "Ks 0.000 0.000 0.000", "d 1.0", "illum 0"]
        if m >= 0:
            mtl_lines.append(f"map_Kd {name}_tex{m:02d}.png")
        else:
            mtl_lines[-4] = "Kd 0.500 0.500 0.500"
    with open(os.path.join(folder, f"{name}.obj"), "w", newline="\n") as f:
        f.write("\n".join(obj_lines) + "\n")
    with open(os.path.join(folder, f"{name}.mtl"), "w", newline="\n") as f:
        f.write("\n".join(mtl_lines) + "\n")


def write_textures(folder, name, prims, textures):
    used = sorted({p["material"] for p in prims if p["material"] >= 0})
    for m in used:
        Image.fromarray(textures[m].rgba, "RGBA").save(os.path.join(folder, f"{name}_tex{m:02d}.png"), optimize=True)
    return used
