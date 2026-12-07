#!/usr/bin/env python3
"""Dev tool: software-render a .glb produced by ff9rip (skinning + optional animation frame)
to a PNG contact sheet, to check orientation, textures, winding and animation."""
import io
import os
import json
import math
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw


def load_glb(path):
    data = open(path, "rb").read()
    jl = struct.unpack_from("<I", data, 12)[0]
    gl = json.loads(data[20:20 + jl])
    bin_ = data[20 + jl + 8:]
    return gl, bin_


def acc(gl, b, i):
    a = gl["accessors"][i]
    v = gl["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    arr = np.frombuffer(b, dtype=dt, count=a["count"] * n, offset=v["byteOffset"])
    return arr.reshape(a["count"], n) if n > 1 else arr


def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def node_local(n, over):
    t = over.get("translation", n.get("translation", [0, 0, 0]))
    r = over.get("rotation", n.get("rotation", [0, 0, 0, 1]))
    m = np.eye(4)
    m[:3, :3] = q2m(r)
    m[:3, 3] = t
    return m


def world_mats(gl, overrides):
    nodes = gl["nodes"]
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    cache = {}

    def w(i):
        if i not in cache:
            loc = node_local(nodes[i], overrides.get(i, {}))
            cache[i] = w(parent[i]) @ loc if i in parent else loc
        return cache[i]
    return [w(i) for i in range(len(nodes))]


def sample_anim(gl, b, ai, t):
    over = {}
    if ai is None:
        return over
    an = gl["animations"][ai]
    for ch in an["channels"]:
        s = an["samplers"][ch["sampler"]]
        times = acc(gl, b, s["input"])
        vals = acc(gl, b, s["output"])
        k = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
        over.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = vals[k]
    return over


def raster(tris_xyz, tris_uv, tex_list, size, cull=True, light=None):
    W = H = size
    img = np.full((H, W, 3), 40, np.float32)
    zb = np.full((H, W), np.inf)
    for (P, UV, tex, N) in zip(tris_xyz, tris_uv, tex_list, light):
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = P
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if cull and area >= 0:   # screen y points down: CCW-front gives negative area
            continue
        if abs(area) < 1e-9:
            continue
        minx, maxx = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, W)
        miny, maxy = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, H)
        if minx >= maxx or miny >= maxy:
            continue
        xs, ys = np.meshgrid(np.arange(minx, maxx) + .5, np.arange(miny, maxy) + .5)
        w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / area
        w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / area
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        z = w0 * z0 + w1 * z1 + w2 * z2
        sub = zb[miny:maxy, minx:maxx]
        m &= z < sub
        if tex is not None:
            u = w0 * UV[0][0] + w1 * UV[1][0] + w2 * UV[2][0]
            v = w0 * UV[0][1] + w1 * UV[1][1] + w2 * UV[2][1]
            th, tw = tex.shape[:2]
            tx = np.clip((u * tw).astype(int), 0, tw - 1)
            ty = np.clip((v * th).astype(int), 0, th - 1)
            c = tex[ty, tx]
            m &= c[..., 3] > 127
            col = c[..., :3].astype(np.float32)
        else:
            col = np.full(xs.shape + (3,), 160, np.float32)
        col = col * np.asarray(N, np.float32).reshape(-1)[None, None, :3]
        sub[m] = z[m]
        img[miny:maxy, minx:maxx][m] = col[m]
    return np.clip(img, 0, 255).astype(np.uint8)


def render(path, out, anim=None, frame=0, size=320, views=(0, 90, 180), cull=True, elevation=0.0):
    gl, b = load_glb(path)
    texs = []
    for im in gl.get("images", []):
        if "uri" in im:   # texture file next to the .glb
            texs.append(np.array(Image.open(os.path.join(os.path.dirname(path), im["uri"])).convert("RGBA")))
            continue
        v = gl["bufferViews"][im["bufferView"]]
        texs.append(np.array(Image.open(io.BytesIO(b[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])).convert("RGBA")))
    ai = None
    if anim is not None and gl.get("animations"):
        ai = anim if isinstance(anim, int) else next(i for i, a in enumerate(gl["animations"]) if a["name"] == anim)
    fps = gl["animations"][ai].get("extras", {}).get("fps", 15) if ai is not None else 15
    over = sample_anim(gl, b, ai, frame / fps)
    W = world_mats(gl, over)
    tris, uvs, tl, cols = [], [], [], []
    if gl.get("skins"):
        skin = gl["skins"][0]
        ibm = acc(gl, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        jm = [W[j] @ ibm[k] for k, j in enumerate(skin["joints"])]
        work = [(gl["meshes"][0], None)]
    else:
        work = [(gl["meshes"][n["mesh"]], W[i]) for i, n in enumerate(gl["nodes"]) if "mesh" in n]
    for mesh, nodemat in work:
        for prim in mesh["primitives"]:
            P = acc(gl, b, prim["attributes"]["POSITION"]).astype(np.float64)
            if nodemat is None:
                J = acc(gl, b, prim["attributes"]["JOINTS_0"])[:, 0]
                Pw = np.array([jm[j][:3, :3] @ p + jm[j][:3, 3] for p, j in zip(P, J)])
            else:
                Pw = P @ nodemat[:3, :3].T + nodemat[:3, 3]
            at = prim["attributes"]
            C = acc(gl, b, at["COLOR_0"])[:, :3] if "COLOR_0" in at else np.ones((len(P), 3))
            UV = acc(gl, b, at["TEXCOORD_0"]) if "TEXCOORD_0" in at else np.zeros((len(P), 2))
            I = acc(gl, b, prim["indices"]).reshape(-1, 3)
            mat = gl["materials"][prim["material"]]
            ti = mat["pbrMetallicRoughness"].get("baseColorTexture", {}).get("index")
            tex = texs[gl["textures"][ti]["source"]] if ti is not None else None
            for t in I:
                tris.append(Pw[t])
                uvs.append(UV[t])
                tl.append(tex)
                cols.append(C[t].mean(axis=0))
    tris = np.array(tris)
    allp = tris.reshape(-1, 3)
    lo, hi = allp.min(0), allp.max(0)
    ctr = (lo + hi) / 2
    ext = max(hi - lo) * 1.1
    panels = []
    for ang in views:
        a = math.radians(ang)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        e = math.radians(elevation)
        E = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
        T = (tris - ctr) @ R.T @ E.T
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        shade = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8]))
        S = np.empty_like(T)
        S[..., 0] = (T[..., 0] / ext + 0.5) * size
        S[..., 1] = (0.5 - T[..., 1] / ext) * size
        S[..., 2] = -T[..., 2]
        panels.append(raster(S, uvs, tl, size, cull, shade[:, None] * np.array(cols)))
    sheet = Image.fromarray(np.hstack(panels))
    d = ImageDraw.Draw(sheet)
    label = path.split("/")[-1] + (f"  anim={gl['animations'][ai]['name']} f{frame}" if ai is not None else "  bind pose")
    d.text((4, 4), label, fill=(255, 255, 0))
    sheet.save(out)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out")
    ap.add_argument("--anim", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--no-cull", action="store_true")
    a = ap.parse_args()
    anim = int(a.anim) if a.anim and a.anim.isdigit() else a.anim
    render(a.glb, a.out, anim, a.frame, cull=not a.no_cull)
