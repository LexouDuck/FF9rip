"""
The world map terrain (FF9.IMG directory 12) and its textures (directory 1).

Terrain file (dir 12, file 1021; file 1031 holds the same blocks indexed column-major):
  header: u16 width=24, height=20, ...; then from +12 one u32 pair per grid cell
  (row-major): entry A = the block normally shown, entry B = an alternate block that
  replaces it at some point in the story (25 cells). Each u32 = start sector (low 16 bits)
  | sector count (bits 16-23) | flags; count 0 = no block.
  block: u8 sub-mesh count (always 4) + flag bytes, u32 size, u32 offset[4] (from block
  start). The 4 sub-meshes are the 2x2 quadrants of the cell (8192 units each, cells are
  16384 units), quadrant k at (k % 2, k // 2).
  sub-mesh: u16 vertex count, u16 triangle count, u32 vertex offset, u32 triangle offset
  (from block start), 24 more bytes (not needed).
  vertex: i16 x, y (height, PS1 Y points down), z (runs opposite to grid rows), i16 unknown.
  triangle (16 bytes): u8 i0, i1, i2, kind (0 land, 1 water) | u8 u0, v0, u16 CLUT |
  u8 u1, v1, u16 tpage | u8 u2, v2, u16 unknown.

Textures: a library of 154 TIMs with absolute VRAM positions (dir 1, file 10002, entry
type 0, object 1081). The game uploads all of it and keeps it resident everywhere on the
world map; checked against six VRAM dumps from different regions (texel and palette data
match except animated water/lava areas and colour-cycled palette entries, for which the
library holds the first frame).

A few polygons (tpage on VRAM row 0, i.e. the frame buffer, additive blending) are
screen-space effects (heat haze, whirlpools, craters); they are kept as separate
semi-transparent "effects" objects without a texture.
"""
import struct

import numpy as np

from ff9img import SCALE, SECTOR, FormatError, read_tim
from battlescene import StaticModel
from vram import VRAM

TERRAIN_DIRECTORY = 12
TEXTURE_DIRECTORY = 1
TEXTURE_LIBRARY_ID = 1081
GRID_W, GRID_H = 24, 20
CELL = 16384
QUAD = 8192


def directory_files(img, d):
    info = img.dirs[d]
    base = info["info_sector"] * SECTOR
    out = []
    for i in range(info["file_count"]):
        fid = img.u16(base + 8 * i)
        s0 = img.u32(base + 8 * i + 4)
        s1 = img.u32(base + 8 * (i + 1) + 4)
        out.append((fid, s0 * SECTOR, (s1 - s0) * SECTOR))
    return out


def find_texture_library(img):
    """Address of the world-map texture library (an object with ID 1081 in an entry of
    type 0 inside a directory-1 data block)."""
    for _fid, addr, size in directory_files(img, TEXTURE_DIRECTORY):
        if size <= 0 or addr >= img.size or img.u8(addr) != 0xDB:
            continue
        try:
            blk = img.read_block(addr, None)
        except (FormatError, struct.error, IndexError):
            continue
        for e in blk.entries:
            if e.type != 0x00:
                continue
            try:
                hdr = img.read_file_header(e.addr)
            except (FormatError, struct.error, IndexError):
                continue
            for oid, p in hdr.objects():
                if oid == TEXTURE_LIBRARY_ID:
                    return p
    return None


def world_vram(img):
    lib = find_texture_library(img)
    if lib is None:
        raise FormatError("world-map texture library not found")
    n = img.u32(lib)
    vram = VRAM()
    for k in range(n):   # file order: the 4-bit palettes overwrite the 8-bit palettes' unused tails
        vram.load_tim(img, lib + img.u32(lib + 4 + 4 * k))
    return vram


def terrain_files(img):
    """(file id, address) of every terrain file that looks like one (24x20 header)."""
    out = []
    for fid, addr, size in directory_files(img, TERRAIN_DIRECTORY):
        if size and struct.unpack_from("<2H", img.buf, addr) == (GRID_W, GRID_H):
            out.append((fid, addr))
    return out


def read_cells(img, addr, layer):
    """Yield (cell x, cell y, block address) for one layer (0 = normal, 1 = alternate)."""
    table = struct.unpack_from(f"<{2 * GRID_W * GRID_H}I", img.buf, addr + 12)
    for cell in range(GRID_W * GRID_H):
        v = table[2 * cell + layer]
        if (v >> 16) & 0xFF:
            yield cell % GRID_W, cell // GRID_W, addr + (v & 0xFFFF) * SECTOR


def read_block(img, blk):
    """Yield (quadrant, vertices (n,4) int16, triangles (m,16) uint8) for a block."""
    count = img.u8(blk)
    if count != 4:
        raise FormatError(f"unexpected sub-mesh count {count}")
    for q, off in enumerate(struct.unpack_from("<4I", img.buf, blk + 8)):
        nv, ntri, voff, toff = struct.unpack_from("<HHII", img.buf, blk + off)
        verts = np.frombuffer(img.buf, "<i2", nv * 4, blk + voff).reshape(-1, 4)
        tris = np.frombuffer(img.buf, np.uint8, ntri * 16, blk + toff).reshape(-1, 16)
        if len(tris) and int(tris[:, :3].max()) >= nv:
            raise FormatError("triangle index out of range")
        yield q, verts, tris


def build_world(img, addr, vram, layer, name):
    """One layer of the world map as a StaticModel (objects per cell: land/water/effects)."""
    cells = list(read_cells(img, addr, layer))
    # pass 1: collect polygons, and the UV area each (tpage, CLUT) uses, for cropping
    polys = []
    used = {}
    for cx, cy, blk in cells:
        for q, verts, tris in read_block(img, blk):
            ox = cx * CELL + (q % 2) * QUAD - GRID_W * CELL / 2
            oz = cy * CELL + (q // 2) * QUAD - GRID_H * CELL / 2
            # native (x, y down, z) -> Y-up: x east, y up, z = grid row direction (south)
            pos = np.stack([verts[:, 0] + ox, -verts[:, 1].astype(np.float64),
                            oz - verts[:, 2]], axis=1) * SCALE
            clut = tris[:, 6].astype(np.int32) | tris[:, 7].astype(np.int32) << 8
            tpage = tris[:, 10].astype(np.int32) | tris[:, 11].astype(np.int32) << 8
            uv = tris[:, [4, 5, 8, 9, 12, 13]].reshape(-1, 3, 2).astype(np.int32)
            effect = ((tpage >> 4) & 1) == 0          # texture page on the frame buffer
            for k in range(len(tris)):
                if not effect[k]:
                    key = (int(tpage[k]) & 0x19F, int(clut[k]))
                    u = used.setdefault(key, [255, 255, 0, 0])
                    a = uv[k]
                    u[0] = min(u[0], a[:, 0].min())
                    u[1] = min(u[1], a[:, 1].min())
                    u[2] = max(u[2], a[:, 0].max())
                    u[3] = max(u[3], a[:, 1].max())
            polys.append((cx, cy, pos, tris, clut, tpage, uv, effect))

    model = StaticModel(name)
    crops = {}
    for i, key in enumerate(sorted(used)):
        page = vram.page(key[0], key[1])
        if page is None:
            continue
        u0, v0, u1, v1 = used[key]
        crops[key] = (page[v0:v1 + 1, u0:u1 + 1].copy(), int(u0), int(v0))
        model.materials[key] = dict(name=f"tex{len(crops) - 1:03d}", texture=crops[key][0],
                                    blend=None, slot=key)
    fx_key = ("fx", None)
    untex_key = ("untextured", None)

    objects = {}
    for cx, cy, pos, tris, clut, tpage, uv, effect in polys:
        for k in range(len(tris)):
            kind = "effects" if effect[k] else ("water" if tris[k, 3] else "land")
            key = fx_key if effect[k] else (int(tpage[k]) & 0x19F, int(clut[k]))
            if key not in model.materials:
                key = fx_key if effect[k] else untex_key
                if key not in model.materials:
                    model.materials[key] = dict(
                        name="effect_screen_additive" if key == fx_key else "untextured",
                        texture=None, blend="add" if key == fx_key else None, slot=key)
            oname = f"Block_{cx:02d}_{cy:02d}" + ("" if kind == "land" else f"_{kind}")
            prims = objects.setdefault(oname, {})
            pr = prims.setdefault(key, dict(pos=[], uv=[], tris=[]))
            base = len(pr["pos"])
            tex = crops.get(key)
            for c in range(3):
                pr["pos"].append(pos[tris[k, c]])
                if tex:
                    img_, u0, v0 = tex
                    pr["uv"].append(((uv[k, c, 0] - u0) / img_.shape[1], (uv[k, c, 1] - v0) / img_.shape[0]))
                else:
                    pr["uv"].append((0.0, 0.0))
            # same front-face convention as the other models: terrain faces up
            pr["tris"].append([base, base + 2, base + 1])

    for oname in sorted(objects):
        out = []
        for key, pr in objects[oname].items():
            p = np.array(pr["pos"], np.float32)
            t = np.array(pr["tris"], np.uint32)
            n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), [0.0, 1.0, 0.0])   # degenerate faces
            nrm = np.repeat(n, 3, axis=0).astype(np.float32)   # flat: 3 unique corners per face
            out.append(dict(material=key, pos=p, uv=np.array(pr["uv"], np.float32),
                            col=np.ones((len(p), 4), np.float32), nrm=nrm, tris=t))
        out.sort(key=lambda d: model.materials[d["material"]]["name"])
        model.objects.append((oname, out))
    return model
