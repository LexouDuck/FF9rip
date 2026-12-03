"""
Reader for the PlayStation version of Final Fantasy IX's FF9.IMG archive:
archive tree, battle/field/world models, TIM textures and bone animations.

Format knowledge comes from the Qhimm community, arcanis' trivia.ff9 wiki and
Chev's FF9_Blender_Importer (https://github.com/Chevluh/FF9_Blender_Importer),
whose coordinate conventions are reproduced here so results match it.
"""
import math
import mmap
import struct

import numpy as np

SECTOR = 2048

# entry types inside data blocks
T_MODEL = 0x02
T_ANIM = 0x03
T_TIM = 0x04
T_MATINFO = 0x12      # CLUT / tpage info used by field & world models
T_DATABLOCK = 0x1B
DB_MARK = 0xDB

DIR_TYPE_NORMAL = 0x02

SCALE = 1.0 / 256.0

DIRECTORY_NAMES = {
    3: "world",      # world-map models
    4: "field",      # field / story models (NPCs, party, props)
    7: "enemy",      # battle enemy models
    8: "weapon",     # battle weapons
    10: "party",     # battle party models
}
# Animation frame rates. The engine advances one animation frame per logic tick, and the
# PS1 logic rates are battle 15, field 30, world map 20 ticks/s (Memoria's BattleTPS /
# FieldTPS / WorldTPS defaults). An animation's own name says which engine plays it
# (ANH_<class>_B0_... battle, _F0_ field, _W0_ world map); that wins over the archive
# directory, since e.g. field models of party members are stored with the battle models.
KIND_FPS = {"B": 15, "F": 30, "W": 20}
DIRECTORY_FPS = {3: 20, 4: 30, 7: 15, 8: 15, 10: 15}


def animation_fps(anim_name, directory):
    parts = (anim_name or "").split("_")
    if len(parts) > 2 and parts[0] == "ANH" and parts[2][:1] in KIND_FPS:
        return KIND_FPS[parts[2][0]]
    return DIRECTORY_FPS.get(directory, 15)


class FormatError(Exception):
    pass


# --------------------------------------------------------------------------- archive

class Entry:
    __slots__ = ("type", "addr", "block")

    def __init__(self, typ, addr, block):
        self.type, self.addr, self.block = typ, addr, block


class Block:
    """A 0xDB data block: a list of typed entries, plus child blocks."""

    def __init__(self, addr, parent):
        self.addr = addr
        self.parent = parent
        self.entries = []
        self.children = []

    def walk_entries(self, typ):
        """Depth-first: own entries first, then children (same order as Chev's importer)."""
        for e in self.entries:
            if e.type == typ:
                yield e
        for c in self.children:
            yield from c.walk_entries(typ)


class FileHeader:
    def __init__(self, ids, ptrs, end):
        self.ids = ids
        self.ptrs = ptrs
        self.end = end

    def objects(self):
        return list(zip(self.ids, self.ptrs))

    def size_of(self, i):
        later = [p for p in self.ptrs if p > self.ptrs[i]]
        nxt = min(later) if later else self.end
        return max(0, nxt - self.ptrs[i])


class FF9Img:
    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        self.buf = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.size = len(self.buf)
        self._read_index()

    def close(self):
        self.buf.close()
        self._f.close()

    # primitive readers
    def u8(self, o): return self.buf[o]
    def u16(self, o): return struct.unpack_from("<H", self.buf, o)[0]
    def i16(self, o): return struct.unpack_from("<h", self.buf, o)[0]
    def u32(self, o): return struct.unpack_from("<I", self.buf, o)[0]
    def i32(self, o): return struct.unpack_from("<i", self.buf, o)[0]
    def u24(self, o): return self.buf[o] | (self.buf[o + 1] << 8) | (self.buf[o + 2] << 16)

    def _read_index(self):
        if self.buf[0:4] != b"FF9 ":
            raise FormatError("not an FF9.IMG file (missing 'FF9 ' magic)")
        count = self.u32(8)
        self.dirs = []
        for i in range(count):
            o = 16 + 16 * i
            self.dirs.append(dict(type=self.u32(o), file_count=self.u32(o + 4),
                                  info_sector=self.u32(o + 8), first_sector=self.u32(o + 12)))

    def read_file_header(self, addr):
        count = self.u8(addr + 1)
        if self.u16(addr + 2) != 0:
            raise FormatError(f"bad file header at {addr:#x}")
        ids = [self.u16(addr + 4 + 2 * i) for i in range(count)]
        p = addr + 4 + 2 * count + (2 if count % 2 else 0)
        ptrs = []
        for i in range(count):
            ptrs.append(p + self.i32(p))
            p += 4
        end = p + self.u32(p)
        return FileHeader(ids, ptrs, end)

    def read_block(self, addr, parent, depth=0):
        if depth > 8 or addr >= self.size or self.u8(addr) != DB_MARK:
            raise FormatError(f"not a data block at {addr:#x}")
        blk = Block(addr, parent)
        count = self.u8(addr + 1)
        if self.u16(addr + 2) != 0:
            raise FormatError(f"bad data block header at {addr:#x}")
        for i in range(count):
            p = addr + 4 + 4 * i
            blk.entries.append(Entry(self.u8(p + 3), p + self.u24(p), blk))
        for e in blk.entries:
            if e.type == T_DATABLOCK:
                hdr = self.read_file_header(e.addr)
                for ptr in hdr.ptrs:
                    blk.children.append(self.read_block(ptr, blk, depth + 1))
        return blk

    def directory_blocks(self, d):
        info = self.dirs[d]
        if info["type"] != DIR_TYPE_NORMAL:
            return []
        base = info["info_sector"] * SECTOR
        blocks = []
        for i in range(info["file_count"]):
            o = base + 8 * i
            sector = self.u32(o + 4)
            addr = sector * SECTOR
            if addr >= self.size or self.u8(addr) != DB_MARK:
                continue
            try:
                blocks.append(self.read_block(addr, None))
            except (FormatError, struct.error, IndexError):
                continue
        return blocks


# --------------------------------------------------------------------------- TIM / colours

def psx_color_to_rgba(words):
    """uint16 array of PSX 15-bit colours -> uint8 RGBA (black w/o STP bit = transparent)."""
    w = np.asarray(words, dtype=np.uint16)
    r = (w & 31).astype(np.uint16)
    g = ((w >> 5) & 31).astype(np.uint16)
    b = ((w >> 10) & 31).astype(np.uint16)
    out = np.empty(w.shape + (4,), dtype=np.uint8)
    out[..., 0] = (r * 527 + 23) >> 6
    out[..., 1] = (g * 527 + 23) >> 6
    out[..., 2] = (b * 527 + 23) >> 6
    out[..., 3] = np.where(w == 0, 0, 255)
    return out


def read_tim(img, addr):
    if img.u8(addr) != 0x10:
        raise FormatError(f"not a TIM at {addr:#x}")
    flags = img.u32(addr + 4)
    tim = dict(format=flags & 3, clut=None, clut_rect=None)
    p = addr + 8
    if flags & 8:
        length = img.u32(p)
        x, y, w, h = (img.u16(p + 4), img.u16(p + 6), img.u16(p + 8), img.u16(p + 10))
        tim["clut_rect"] = (x, y, w, h)
        tim["clut"] = np.frombuffer(img.buf, dtype="<u2", count=w * h, offset=p + 12).reshape(h, w).copy()
        p += length
    x, y, w, h = (img.u16(p + 4), img.u16(p + 6), img.u16(p + 8), img.u16(p + 10))
    tim["rect"] = (x, y, w, h)  # w in 16-bit words
    if tim["format"] == 3:
        raw = np.frombuffer(img.buf, dtype=np.uint8, count=w * h * 2, offset=p + 12)
        tim["data"] = raw.copy()
    else:
        tim["data"] = np.frombuffer(img.buf, dtype="<u2", count=w * h, offset=p + 12).reshape(h, w).copy()
    return tim


def expand_indices(words, mode):
    """Expand a (h, w) array of 16-bit VRAM words into palette indices."""
    if mode == 0:
        shifts = np.array([0, 4, 8, 12], dtype=np.uint16)
        idx = (words[..., None] >> shifts) & 0xF
    else:
        shifts = np.array([0, 8], dtype=np.uint16)
        idx = (words[..., None] >> shifts) & 0xFF
    return idx.reshape(words.shape[0], -1)


def tim_to_rgba(tim):
    """Standalone TIM -> RGBA image (used for battle models)."""
    fmt = tim["format"]
    x, y, w, h = tim["rect"]
    if fmt in (0, 1):
        idx = expand_indices(tim["data"], fmt)
        pal = psx_color_to_rgba(tim["clut"][0]) if tim["clut"] is not None else None
        if pal is None:
            g = (idx * (255 // (15 if fmt == 0 else 255))).astype(np.uint8)
            return np.dstack([g, g, g, np.full_like(g, 255)])
        return pal[np.clip(idx, 0, len(pal) - 1)]
    if fmt == 2:
        return psx_color_to_rgba(tim["data"])
    # 24 bpp
    width = w * 2 // 3
    raw = tim["data"].reshape(h, w * 2)[:, : width * 3].reshape(h, width, 3)
    return np.dstack([raw, np.full((h, width), 255, np.uint8)])


def tim_page_to_rgba(page_tim, clut_tim, info):
    """Field/world models: build a texture from a texture page TIM, a CLUT TIM and a
    material record (tpage, clut, texture window) - mirrors Chev's timToImageEx."""
    mode = info["tex_mode"]
    if mode == 2:
        palette = None
    else:
        n = 16 if mode == 0 else 256
        cx, cy, cw, ch = clut_tim["rect"]
        flat = clut_tim["data"].reshape(-1)
        origin = (info["clut"][1] - cy) * cw + info["clut"][0] - cx
        palette = psx_color_to_rgba(flat[origin: origin + n])
        if len(palette) < n:
            palette = np.vstack([palette, np.zeros((n - len(palette), 4), np.uint8)])
    px, py, pw, ph = page_tim["rect"]
    wx, wy = info["window"]
    x = (wx >> (2 - mode)) + info["tpage"][0] - px if mode < 2 else wx + info["tpage"][0] - px
    y = wy + info["tpage"][1] - py
    words = page_tim["data"]
    words = np.roll(np.roll(words, -y, axis=0), -x, axis=1)
    if mode == 2:
        return psx_color_to_rgba(words)
    return palette[expand_indices(words, mode)]


def read_material_infos(img, addr):
    """FILETYPE 0x12 object: per-model tpage/clut/window records (field & world)."""
    count = img.u8(addr + 1)
    models = []
    p = addr + 4
    for _ in range(count):
        start = p
        mesh_id = img.u16(p)
        default_anim = img.u16(p + 2)
        t = img.u32(p + 4)
        models.append(dict(mesh_id=mesh_id, default_anim=default_anim,
                           count=t >> 24, ptr=start + (t & 0xFFFFFF)))
        p += 12
    for m in models:
        q = m["ptr"]
        mats = []
        for _ in range(m["count"]):
            tp = img.u16(q)
            cl = img.u16(q + 2)
            q += 4
            mats.append(dict(tpage=((tp & 15) * 64, ((tp >> 4) & 1) * 256),
                             tex_mode=(tp >> 7) & 3, blend=(tp >> 5) & 3,
                             clut=((cl & 63) * 16, (cl >> 6) & 0x1FF)))
        for mat in mats:
            mat["window"] = (img.i16(q), img.i16(q + 2))
            q += 4
        m["materials"] = mats
    return models


# --------------------------------------------------------------------------- models

class Mesh:
    """One FF9 model: bones, and per-group vertices (in bone space) and polygons."""

    def __init__(self):
        self.bones = []      # list of (length, parent)
        self.groups = []     # list of dicts


def read_model(img, addr):
    m = Mesh()
    bone_count = img.u8(addr + 2)
    group_count = img.u8(addr + 3)
    bones_ptr = addr + img.u32(addr + 12)
    groups_ptr = addr + img.u32(addr + 16)
    if bones_ptr != addr + 20 or groups_ptr != bones_ptr + 4 * bone_count:
        raise FormatError(f"model header pointers inconsistent at {addr:#x}")
    if bone_count == 0 or group_count == 0:
        raise FormatError("empty model")
    for i in range(bone_count):
        o = bones_ptr + 4 * i
        m.bones.append((img.u24(o), img.u8(o + 3)))
    for gi in range(group_count):
        o = groups_ptr + 40 * gi
        counts = [img.u16(o + 2 + 2 * k) for k in range(6)]
        g = dict(counts=counts,
                 vtx_ptr=addr + img.u32(o + 24),
                 poly_ptr=addr + img.u32(o + 28),
                 uv_ptr=addr + img.u32(o + 32))
        _read_group(img, g)
        m.groups.append(g)
    return m


def _read_group(img, g):
    aq, at, bq, bt, cq, ct = g["counts"]
    p = g["poly_ptr"]
    faces = []   # (verts tuple, uv tuple or None, material or -1, colour)
    for _ in range(aq):
        v = struct.unpack_from("<4H", img.buf, p)
        uv = struct.unpack_from("<4H", img.buf, p + 8)
        col = tuple(img.buf[p + 16: p + 19])
        mat = img.u8(p + 19)
        faces.append((v, uv, mat, col))
        p += 24
    for _ in range(at):
        v = struct.unpack_from("<3H", img.buf, p)
        mat = img.u8(p + 6)
        col = tuple(img.buf[p + 8: p + 11])
        uv = struct.unpack_from("<3H", img.buf, p + 12)
        faces.append((v, uv, mat, col))
        p += 20
    # B and C polygons are untextured (gouraud/flat); colour layout not documented,
    # so they get a neutral material.
    for n, cnt, stride in ((4, bq, 32), (3, bt, 24), (4, cq, 24), (3, ct, 20)):
        for _ in range(cnt):
            v = struct.unpack_from(f"<{n}H", img.buf, p)
            faces.append((v, None, -1, (128, 128, 128)))
            p += stride
    max_v = max((max(f[0]) for f in faces), default=-1)
    max_uv = max((max(f[1]) for f in faces if f[1] is not None), default=-1)
    raw = np.frombuffer(img.buf, dtype=np.uint8, count=8 * (max_v + 1), offset=g["vtx_ptr"]).reshape(-1, 8)
    g["positions"] = raw[:, :6].copy().view("<i2").reshape(-1, 3).astype(np.float64)
    g["vbone"] = raw[:, 6].astype(np.int32)
    g["uvs"] = np.frombuffer(img.buf, dtype=np.uint8, count=2 * (max_uv + 1),
                             offset=g["uv_ptr"]).reshape(-1, 2).astype(np.float64)
    g["faces"] = faces


# --------------------------------------------------------------------------- animation

def quat_axis(axis, angle):
    s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s])


def qmul(a, b):
    """Hamilton product, arrays (..., 4) as w,x,y,z."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def axis_quats(axis, angles):
    half = angles / 2
    s = np.sin(half)
    return np.stack([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], axis=-1)


class Animation:
    def __init__(self, anim_id, frames, root_loc, quats):
        self.id = anim_id
        self.frames = frames
        self.root_loc = root_loc   # (F, 3)   Blender bone-local convention
        self.quats = quats         # (F, B, 4) Blender bone-local convention


def anim_bone_count(img, addr, size=None):
    """Number of bones an animation was authored for. The per-bone angle table (8 bytes
    per bone) is immediately followed by the per-frame data it references, or by the
    low-bits table / end of the object when every channel is constant."""
    hi = img.u32(addr + 12)
    lo = img.u32(addr + 16)
    if hi < 20:
        return None
    limit = float("inf")
    if lo > hi:
        limit = lo
    if size:
        limit = min(limit, size)
    n = 0
    while hi + 8 * (n + 1) <= limit and n < 256:
        o = addr + hi + 8 * n
        mask = img.u16(o + 6)
        if mask > 7:
            break
        for k in range(3):
            if not (mask >> k) & 1:
                limit = min(limit, img.u16(o + 2 * k))
        n += 1
    return n


def _channel(img, start, table, bone, frames, low):
    """One bone's yaw/pitch/roll channels from the high table (8 bits per frame, the
    angle's top bits) or the low table (4 bits per frame, two frames packed per byte:
    even frame in the low nibble, odd frame in the high nibble)."""
    o = start + table + 8 * bone
    s = [img.u16(o), img.u16(o + 2), img.u16(o + 4)]
    mask = img.u16(o + 6)
    if mask > 7:
        raise FormatError("invalid rotation mask")
    out = []
    for k in range(3):
        if (mask >> k) & 1:
            val = np.full(frames, s[k] & (0x0F if low else 0xFF), dtype=np.int32)
        elif low:
            packed = np.frombuffer(img.buf, dtype=np.uint8, count=(frames + 1) // 2,
                                   offset=start + s[k]).astype(np.int32)
            f = np.arange(frames)
            val = (packed[f >> 1] >> ((f & 1) * 4)) & 0x0F
        else:
            val = np.frombuffer(img.buf, dtype=np.uint8, count=frames, offset=start + s[k]).astype(np.int32)
        out.append(val if low else val << 4)
    return out


def read_animation(img, addr, anim_id, bone_count):
    if img.u16(addr) != 0:
        raise FormatError("bad animation header")
    frames = img.u16(addr + 2)
    if frames == 0 or frames > 4000:
        raise FormatError("bad frame count")
    X, Y, Z = img.u16(addr + 4), img.u16(addr + 6), img.u16(addr + 8)
    mask = img.u16(addr + 10)
    if mask > 7:
        raise FormatError("invalid position mask")
    hi = img.u32(addr + 12)
    lo = img.u32(addr + 16)

    pos = []
    for k, v in enumerate((X, Y, Z)):
        if (mask >> k) & 1:
            pos.append(np.full(frames, v - 65536 if v & 0x8000 else v, dtype=np.float64))
        else:
            pos.append(np.frombuffer(img.buf, dtype="<i2", count=frames, offset=addr + v).astype(np.float64))
    root_loc = np.stack([pos[0], -pos[1], -pos[2]], axis=-1) * SCALE

    quats = np.empty((frames, bone_count, 4))
    for b in range(bone_count):
        # 12-bit angles (4096 = full turn): high byte << 4 | low nibble
        yaw, pitch, roll = _channel(img, addr, hi, b, frames, low=False)
        if lo:
            ly, lp, lr = _channel(img, addr, lo, b, frames, low=True)
            yaw, pitch, roll = yaw + ly, pitch + lp, roll + lr
        k = 2 * math.pi / 4096.0
        qx = axis_quats((1, 0, 0), yaw * k)
        qy = axis_quats((0, 0, -1), pitch * k)
        qz = axis_quats((0, 1, 0), roll * k)
        quats[:, b] = qmul(qmul(qz, qy), qx)
    root_fix = quat_axis((1, 0, 0), 3 * math.pi / 2)
    quats[:, 0] = qmul(np.broadcast_to(root_fix, quats[:, 0].shape), quats[:, 0])
    return Animation(anim_id, frames, root_loc, quats)


# --------------------------------------------------------------------------- enumeration

class ModelOccurrence:
    """One model object found in the archive, plus where its textures and
    candidate animations live."""

    def __init__(self, img, directory, model_id, addr, size, entry):
        self.img = img
        self.directory = directory
        self.model_id = model_id
        self.addr = addr
        self.size = size
        self.entry = entry

    @property
    def parent(self):
        return self.entry.block

    @property
    def grandparent(self):
        return self.entry.block.parent or self.entry.block

    def raw_bytes(self):
        return bytes(self.img.buf[self.addr: self.addr + self.size])

    def animation_objects(self):
        """(anim_id, addr, size) for every animation in this model's data block."""
        out = []
        for e in self.parent.walk_entries(T_ANIM):
            try:
                hdr = self.img.read_file_header(e.addr)
            except (FormatError, struct.error, IndexError):
                continue
            out.extend((aid, p, hdr.size_of(i)) for i, (aid, p) in enumerate(hdr.objects()))
        return out

    def textures(self):
        """List of Texture objects, one per material index (None = untextured)."""
        img = self.img
        tim_entry = next(self.grandparent.walk_entries(T_TIM), None)
        if tim_entry is None:
            return None
        hdr = img.read_file_header(tim_entry.addr)
        if self.directory in (3, 4):
            mat_entry = next(self.parent.walk_entries(T_MATINFO), None)
            if mat_entry is None:
                return None
            mhdr = img.read_file_header(mat_entry.addr)
            infos = read_material_infos(img, mhdr.ptrs[0])
            info = next((m for m in infos if m["mesh_id"] == self.model_id), None)
            if info is None:
                return None
            tims = [read_tim(img, p) for p in hdr.ptrs]
            out = []
            for mat in info["materials"]:
                wx, wy = mat["window"]
                shift = 2 - mat["tex_mode"] if mat["tex_mode"] < 2 else 0
                # normally the window wraps inside the page's TIM; if no TIM covers the page
                # corner, the window points into a TIM further down VRAM instead
                page = (_find_rect(tims, mat["tpage"])
                        or _find_rect(tims, (mat["tpage"][0] + (wx >> shift), mat["tpage"][1] + wy)))
                clut = _find_rect(tims, mat["clut"])
                if page is None or (clut is None and mat["tex_mode"] < 2):
                    out.append(None)
                    continue
                # whole texture page: crop to the used area later
                out.append(Texture(tim_page_to_rgba(page, clut, mat), 0, 0, crop=True,
                                   ppw=PIXELS_PER_WORD.get(mat["tex_mode"], 1)))
            return out
        out = []
        for p in hdr.ptrs:
            try:
                tim = read_tim(img, p)
                # battle-model UVs are relative to a 128-line band of the texture page
                out.append(Texture(tim_to_rgba(tim), 0, tim["rect"][1] % 128,
                                   ppw=PIXELS_PER_WORD.get(tim["format"], 1)))
            except (FormatError, struct.error, ValueError, IndexError):
                out.append(None)
        return out


PIXELS_PER_WORD = {0: 4, 1: 2, 2: 1}   # TIM format / tpage depth mode -> texels per VRAM word


class Texture:
    """RGBA image plus the offset of its top-left corner in the model's UV space."""

    def __init__(self, rgba, u_off, v_off, crop=False, ppw=2):
        self.rgba, self.u_off, self.v_off, self.crop = rgba, u_off, v_off, crop
        self.ppw = ppw   # texels per 16-bit VRAM word: 4 (4 bpp), 2 (8 bpp) or 1 (15 bpp)

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]


def _find_rect(tims, xy):
    for t in tims:
        x, y, w, h = t["rect"]
        if x <= xy[0] < x + w and y <= xy[1] < y + h:
            return t
    return None


def enumerate_models(img, directory):
    """Yield every ModelOccurrence in one directory of the archive."""
    for blk in img.directory_blocks(directory):
        for e in blk.walk_entries(T_MODEL):
            try:
                hdr = img.read_file_header(e.addr)
            except (FormatError, struct.error, IndexError):
                continue
            for i, (mid, ptr) in enumerate(hdr.objects()):
                yield ModelOccurrence(img, directory, mid, ptr, hdr.size_of(i), e)


# --------------------------------------------------------------------------- helpers

def mesh_hash(mesh):
    """Content hash of the parsed geometry (ignores trailing bytes in the archive)."""
    import hashlib
    h = hashlib.sha1(repr(mesh.bones).encode())
    for g in mesh.groups:
        for k in ("positions", "vbone", "uvs"):
            h.update(g[k].tobytes())
        h.update(repr(g["faces"]).encode())
    return h.hexdigest()[:12]


def crop_textures(mesh, textures):
    """Crop whole-page textures (field/world models) to the region their faces use."""
    if not textures:
        return textures
    out = list(textures)
    for m, tex in enumerate(textures):
        if tex is None or not tex.crop:
            continue
        us = [g["uvs"][list(uv)] for g in mesh.groups for _v, uv, mat, _c in g["faces"]
              if uv is not None and mat == m]
        if not us:
            out[m] = None
            continue
        us = np.vstack(us).astype(int)
        u0, v0 = us.min(axis=0)
        u1, v1 = us.max(axis=0) + 1
        u0, v0 = max(u0, 0), max(v0, 0)
        u1, v1 = min(max(u1, u0 + 1), tex.width), min(max(v1, v0 + 1), tex.height)
        out[m] = Texture(tex.rgba[v0:v1, u0:u1].copy(), tex.u_off + u0, tex.v_off + v0, ppw=tex.ppw)
    return out


def texture_hash(textures):
    import hashlib
    h = hashlib.sha1()
    for t in textures or []:
        h.update(b"-" if t is None else t.rgba.tobytes() + repr((t.u_off, t.v_off)).encode())
    return h.hexdigest()[:12]
