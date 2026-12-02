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

Landmarks (towns, castles, caves, the Iifa tree...) use a second texture source: "packs"
stored in the terrain file itself (a u32 count, u32 offsets, then 8-bit TIMs laid out in a
64-word x 256-line page with palette rows 0-7). The game streams the pack of the nearest
landmark into VRAM (896, 0) with its palettes at (640, 224 + row), so landmark triangles
use pack-relative coordinates: a tpage on VRAM row 0 and a CLUT of (0, row). Which pack:
the block header's third byte is a landmark-set ID. Every pack's content belongs to one
set, and is stored several times in the file. Five sets have two contents, the landmark
before and after a story event (a lava field cooling, damage to buildings, a cave opening);
normal blocks use the first one, alternate blocks the second. The assignment is derived
from the data: each set gets the contents in which all of its triangles fit (palette row
present, UVs inside that TIM), and contents claimed by exactly one set are removed from the
others. Checked against the six VRAM dumps (pack in VRAM (896, 0), palettes in (640, 224+)).
"""
import hashlib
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
    """(file id, address, size) of every terrain file (24x20 header)."""
    out = []
    for fid, addr, size in directory_files(img, TERRAIN_DIRECTORY):
        if size and struct.unpack_from("<2H", img.buf, addr) == (GRID_W, GRID_H):
            out.append((fid, addr, size))
    return out


# --------------------------------------------------------------------------- landmark packs

def landmark_packs(img, addr, size):
    """Distinct landmark texture packs in a terrain file, in file order of first appearance.
    Each: dict(sectors=[...], index=(256, 128) palette indices, palettes={row: RGBA(256,4)},
    rects=[(u0, v0, u1, v1, row)])."""
    from ff9img import expand_indices, psx_color_to_rgba
    packs = {}
    for s in range(size // SECTOR):
        o = addr + s * SECTOR
        n = img.u32(o)
        if not 1 <= n <= 32:
            continue
        offs = struct.unpack_from(f"<{n}I", img.buf, o + 4)
        if offs[0] != 4 + 4 * n or any(x >= y for x, y in zip(offs, offs[1:])):
            continue
        try:
            tims = [read_tim(img, o + x) for x in offs]
        except (FormatError, struct.error, ValueError, IndexError):
            continue
        if any(t["format"] not in (0, 1) or t["clut"] is None for t in tims):
            continue
        h = hashlib.sha1(b"".join(t["data"].tobytes() + t["clut"].tobytes() for t in tims)).hexdigest()
        if h in packs:
            packs[h]["sectors"].append(s)
            continue
        index = np.zeros((256, 128), np.int32)
        palettes, rects = {}, []
        for t in tims:
            x, y, w, hh = t["rect"]
            idx = expand_indices(t["data"], t["format"])
            px = x * (4 if t["format"] == 0 else 2)
            index[y:y + hh, px:px + idx.shape[1]] = idx[:256 - y, :128 - px]
            row = t["clut_rect"][1]
            palettes[row] = psx_color_to_rgba(t["clut"][0])
            rects.append((px, y, px + idx.shape[1], y + hh, row))
        packs[h] = dict(id=len(packs), sectors=[s], index=index, palettes=palettes, rects=rects)
    return list(packs.values())


def _fits(pack, tris):
    """True if every landmark triangle has its palette row in the pack and its UVs inside
    the TIM that owns that palette row."""
    rows = (tris[:, 6].astype(np.int32) | tris[:, 7].astype(np.int32) << 8) >> 6
    u = tris[:, [4, 8, 12]].astype(np.int32)
    v = tris[:, [5, 9, 13]].astype(np.int32)
    ok = np.zeros(len(tris), bool)
    for (u0, v0, u1, v1, row) in pack["rects"]:
        ok |= (rows == row) & (u.min(1) >= u0) & (u.max(1) < u1) & (v.min(1) >= v0) & (v.max(1) < v1)
    return bool(ok.all())


def assign_landmark_packs(img, addr, size):
    """{(cell x, cell y, layer): pack} for every block with landmark triangles."""
    packs = landmark_packs(img, addr, size)
    blocks = []
    for layer in (0, 1):
        for cx, cy, blk in read_cells(img, addr, layer):
            lm = [t[((t[:, 11].astype(np.int32) << 8 | t[:, 10]) >> 4 & 1) == 0] for _q, _v, t in read_block(img, blk)]
            lm = np.vstack(lm)
            if len(lm):
                fits = [p["id"] for p in packs if _fits(p, lm)]
                blocks.append(dict(key=(cx, cy, layer), set=img.u8(blk + 2), layer=layer, fits=fits))
    # candidates per set: union over layers of the contents fitting every block of that layer
    cand, layers = {}, {}
    for bl in blocks:
        layers.setdefault(bl["set"], {}).setdefault(bl["layer"], set(bl["fits"]))
        layers[bl["set"]][bl["layer"]] &= set(bl["fits"])
    for s, per_layer in layers.items():
        cand[s] = sorted(set().union(*per_layer.values()))
    # a content belongs to one set: settle sets with 1 candidate (or 2 = before/after, when the
    # set has alternate blocks), remove what they own from the others, repeat
    owner, final = {}, {}
    changed = True
    while changed:
        changed = False
        for s in sorted(cand):
            if s in final:
                continue
            c = [x for x in cand[s] if owner.get(x, s) == s]
            if len(c) == 1 or (len(c) == 2 and len(layers[s]) == 2):
                final[s] = c
                for x in c:
                    owner[x] = s
                changed = True
    out = {}
    for bl in blocks:
        c = final.get(bl["set"]) or [x for x in cand[bl["set"]] if x not in owner] or bl["fits"]
        c = [x for x in c if x in bl["fits"]] or bl["fits"]
        if c:
            out[bl["key"]] = packs[c[0] if bl["layer"] == 0 else c[-1]]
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


def build_world(img, addr, vram, layer, name, landmarks=None):
    """One layer of the world map as a StaticModel (objects per cell: land, water, landmarks).
    landmarks: result of assign_landmark_packs()."""
    landmarks = landmarks or {}
    cells = list(read_cells(img, addr, layer))
    lm_used = {}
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
            effect = ((tpage >> 4) & 1) == 0          # landmark: pack-relative texture coordinates
            pack = landmarks.get((cx, cy, layer))
            for k in range(len(tris)):
                if effect[k]:
                    if pack is not None:
                        key = ("lm", pack["id"], int(clut[k]) >> 6)
                        u = lm_used.setdefault(key, [255, 255, 0, 0, pack])
                        a = uv[k]
                        u[0] = min(u[0], a[:, 0].min())
                        u[1] = min(u[1], a[:, 1].min())
                        u[2] = max(u[2], a[:, 0].max())
                        u[3] = max(u[3], a[:, 1].max())
                else:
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
    for key in sorted(lm_used):
        u0, v0, u1, v1, pack = lm_used[key]
        rgba = pack["palettes"][key[2]][pack["index"][v0:v1 + 1, u0:u1 + 1]]
        crops[key] = (rgba, int(u0), int(v0))
        model.materials[key] = dict(name=f"landmark{key[1]:02d}_{key[2]}", texture=rgba, blend=None, slot=key)
    fx_key = ("fx", None)
    untex_key = ("untextured", None)

    objects = {}
    for cx, cy, pos, tris, clut, tpage, uv, effect in polys:
        pack = landmarks.get((cx, cy, layer))
        for k in range(len(tris)):
            kind = "landmarks" if effect[k] else ("water" if tris[k, 3] else "land")
            if effect[k]:
                key = ("lm", pack["id"], int(clut[k]) >> 6) if pack is not None else fx_key
            else:
                key = (int(tpage[k]) & 0x19F, int(clut[k]))
            if key not in model.materials:
                key = fx_key if effect[k] else untex_key
                if key not in model.materials:
                    model.materials[key] = dict(
                        name="landmark_untextured" if key == fx_key else "untextured",
                        texture=None, blend=None, slot=key)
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
