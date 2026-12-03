"""
Battle backgrounds ("battle scenes", FF9.IMG directory 6): static textured meshes made of
several objects, with per-face colours (baked shading) that tint the texture, and some
semi-transparent faces. Format knowledge from Hades Workshop (Tirlititi).
"""
import struct

import numpy as np

from ff9img import SCALE, T_TIM, FormatError
from vram import VRAM

T_BATTLE_SCENE = 0x0C
SCENE_DIRECTORY = 6


class StaticModel:
    """Generic static model: named objects made of per-material primitives, plus materials.
    prim: dict(material, pos (N,3), uv (N,2), col (N,4), nrm (N,3), tris (M,3))
    material: dict(name, texture RGBA or None, blend None|'half'|'add'|'sub'|'quarter')"""

    def __init__(self, name):
        self.name = name
        self.objects = []          # list of (object name, [prims])
        self.materials = {}        # key -> material dict


BLEND_MODES = ["half", "add", "sub", "quarter"]   # PSX semi-transparency modes 0-3


def read_scene(img, addr):
    u16 = lambda o: struct.unpack_from("<H", img.buf, o)[0]
    hdr = struct.unpack_from("<12H", img.buf, addr)
    _total, _faces, nobj, objoff, ntex, texoff, nvert, vertoff, _a, _b, _c, _d = hdr
    if nobj == 0 or nvert == 0 or nobj > 256:
        raise FormatError("empty battle scene")
    verts = np.frombuffer(img.buf, "<i2", nvert * 3, addr + vertoff).reshape(-1, 3).astype(np.float64)
    slots = [struct.unpack_from("<2H", img.buf, addr + texoff + 4 * i) for i in range(ntex)]
    objects = []
    for i in range(nobj):
        o = addr + objoff + 16 * i
        _tim, nv, vbase, toff, foff, uvoff, nq, nt = struct.unpack_from("<8H", img.buf, o)
        faces = []
        attr = img.buf[o + toff: o + toff + 4 * (nq + nt)]
        idx = struct.unpack_from(f"<{4 * nq + 3 * nt}H", img.buf, o + foff)
        uvs = img.buf[o + uvoff: o + uvoff + 2 * (4 * nq + 3 * nt)]
        for j in range(nq + nt):
            quad = j < nq
            n = 4 if quad else 3
            first = 4 * j if quad else 4 * nq + 3 * (j - nq)
            vi = [vbase + idx[first + k] // 4 for k in range(n)]
            uv = [(uvs[2 * (first + k)], uvs[2 * (first + k) + 1]) for k in range(n)]
            r, g, b, tex = attr[4 * j: 4 * j + 4]
            faces.append(dict(v=vi, uv=uv, col=(r, g, b), slot=tex & 0x1F,
                              semi=(tex >> 5) & 1, abr=(tex >> 6) & 3))
        objects.append(faces)
    return verts, slots, objects


def build_scene(img, block, scene_id, name):
    entry = next(block.walk_entries(T_BATTLE_SCENE))
    hdr = img.read_file_header(entry.addr)
    sid, addr = hdr.objects()[0]
    verts, slots, objects = read_scene(img, addr)
    vram = VRAM()
    for e in block.walk_entries(T_TIM):
        for p in img.read_file_header(e.addr).ptrs:
            try:
                vram.load_tim(img, p)
            except (FormatError, struct.error, ValueError, IndexError):
                pass
    pages = [vram.page(tp, cl) for tp, cl in slots]

    model = StaticModel(name)
    # crop every texture slot to the area its faces use
    used = {}
    for faces in objects:
        for f in faces:
            used.setdefault(f["slot"], []).extend(f["uv"])
    crops = {}
    for s, uvl in used.items():
        if s >= len(pages) or pages[s] is None:
            continue
        a = np.array(uvl)
        u0, v0 = a.min(axis=0)
        u1, v1 = a.max(axis=0) + 1
        crops[s] = (pages[s][v0:v1, u0:u1].copy(), int(u0), int(v0))

    world = np.stack([verts[:, 0], -verts[:, 1], -verts[:, 2]], axis=1) * SCALE   # Y-down -> Y-up
    for oi, faces in enumerate(objects):
        prims = {}
        nacc = {}
        faces_seen = {}   # frozenset of vertex ids -> times seen
        for f in faces:
            tex = crops.get(f["slot"])
            key = (f["slot"] if tex else -1, BLEND_MODES[f["abr"]] if f["semi"] else None)
            if key not in model.materials:
                model.materials[key] = dict(
                    name=(f"tex{key[0]:02d}" if key[0] >= 0 else "untextured") + (f"_{key[1]}" if key[1] else ""),
                    texture=tex[0] if tex else None, blend=key[1], slot=key[0])
            pr = prims.setdefault(key, dict(keys={}, pos=[], uv=[], col=[], vid=[], tris=[]))
            # PSX quads are zigzag ordered (0 1 / 2 3). Same front-face convention as the
            # character models: sky domes and walls face inwards, floors face up.
            tris = [(0, 2, 3), (0, 3, 1)] if len(f["v"]) == 4 else [(0, 2, 1)]
            # a face repeating an earlier face's vertices (the back of a double-sided
            # surface) gets its own vertex copies, as in exporters.build_geometry
            side = 0
            for t in tris:
                fkey = frozenset(f["v"][i] for i in t)
                side = max(side, faces_seen.get(fkey, 0))
            for t in tris:
                fkey = frozenset(f["v"][i] for i in t)
                faces_seen[fkey] = faces_seen.get(fkey, 0) + 1
            corners = []
            for k, vi in enumerate(f["v"]):
                if tex:
                    img_, u0, v0 = tex
                    uv = ((f["uv"][k][0] - u0) / img_.shape[1], (f["uv"][k][1] - v0) / img_.shape[0])
                else:
                    uv = (0.0, 0.0)
                ck = (vi, uv, f["col"], side)
                if ck not in pr["keys"]:
                    pr["keys"][ck] = len(pr["pos"])
                    pr["pos"].append(world[vi])
                    pr["uv"].append(uv)
                    pr["col"].append([min(c / 128.0, 1.0) for c in f["col"]] + [1.0])
                    pr["vid"].append((vi, side))
                corners.append(pr["keys"][ck])
            for t in tris:
                pr["tris"].append([corners[t[0]], corners[t[1]], corners[t[2]]])
                a_, b_, c_ = (world[f["v"][t[i]]] for i in range(3))
                n = np.cross(b_ - a_, c_ - a_)
                for i in range(3):
                    nk = (f["v"][t[i]], side)
                    nacc[nk] = nacc.get(nk, 0) + n
        out = []
        for key in sorted(prims, key=lambda k: (k[0], k[1] or "")):
            pr = prims[key]
            nrm = np.array([nacc.get(v, np.array([0.0, 1.0, 0.0])) for v in pr["vid"]], np.float64)
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(ln > 1e-12, nrm / np.maximum(ln, 1e-12), [0.0, 1.0, 0.0])
            out.append(dict(material=key, pos=np.array(pr["pos"], np.float32),
                            uv=np.array(pr["uv"], np.float32), col=np.array(pr["col"], np.float32),
                            nrm=nrm.astype(np.float32), tris=np.array(pr["tris"], np.uint32)))
        model.objects.append((f"Object_{oi + 1:02d}", out))
    return sid, model


def enumerate_scenes(img):
    for blk in img.directory_blocks(SCENE_DIRECTORY):
        e = next(blk.walk_entries(T_BATTLE_SCENE), None)
        if e is None:
            continue
        try:
            hdr = img.read_file_header(e.addr)
        except (FormatError, struct.error, IndexError):
            continue
        if hdr.ids:
            yield hdr.ids[0], blk
