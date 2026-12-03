"""
Texture animations: blinking eyes, mouth flaps and the like (FF9.IMG entry type 0x19).

The PS1 animates these by copying small rectangles of texture over the model's texture in
VRAM. An 0x19 entry holds one object per animated model:

    u16 count, u16 pad
    count x 20-byte animation headers (Memoria: GEOTEXANIMHEADER):
        u8  flags, u8 numframes, s16 rate     frames advanced per tick, 4.12 fixed point
        u16 randmin, u16 randrange            random wait (ticks) between plays (blinks)
        s32 frame (runtime)
        u8  count                             number of target rectangles (always 1 here)
        u8  texID                             texture the source frames are read from
        s16 lastframe (runtime)
        u32 offset -> { u16 x, y, w, h; u32 offset -> numframes x (u16 x, u16 y) }

x and w are in 16-bit VRAM words (2 texels at 8 bpp, 4 at 4 bpp), y and h in lines,
relative to the texture's own origin (texture-local / UV space).

Which model an object belongs to: field-style blocks have a material-info entry (0x12)
whose 12-byte per-model records carry the object ID at +8 (0xFFFF = none). Blocks without
one hold a single model and a single object.

The data doesn't say which texture the target rectangle is in. Battle models (enemies,
weapons, party battle models) copy within texture texID. Models played by the field
engine (field and world-map models, and the party members' field models stored with
the battle models) read the frames from texture texID but paste them into the texture
whose polygons draw that spot (e.g. Vivi's eye frames are stored in texture 0 and shown
on texture 1); that one is found from the model's UVs.
"""
import struct

import numpy as np
from PIL import Image, ImageDraw

from ff9img import T_MATINFO

T_TEXANIM = 0x19


class TexAnim:
    def __init__(self, flags, frames, rate, randmin, randrange, tex_id, rects):
        self.flags = flags
        self.frames = frames          # number of frames
        self.rate = rate              # frames per tick, 4.12 fixed point (4096 = 1)
        self.randmin = randmin
        self.randrange = randrange
        self.tex_id = tex_id
        self.rects = rects            # [(x, y, w, h, [(sx, sy), ...]), ...] in VRAM words/lines


def read_texanims(img, addr):
    count = img.u16(addr)
    if count == 0 or count > 64:
        return []
    out = []
    for i in range(count):
        h = addr + 4 + 20 * i
        flags, frames, rate, randmin, randrange = struct.unpack_from("<BBhHH", img.buf, h)
        nrect, tex_id = img.u8(h + 12), img.u8(h + 13)
        ofs = img.u32(h + 16)
        rects = []
        for j in range(nrect):
            x, y, w, hh, so = struct.unpack_from("<4hI", img.buf, addr + ofs + 12 * j)
            srcs = [struct.unpack_from("<2h", img.buf, addr + so + 4 * f) for f in range(frames)]
            rects.append((x, y, w, hh, srcs))
        out.append(TexAnim(flags, frames, rate, randmin, randrange, tex_id, rects))
    return out


def find_texanims(img, occ):
    """Texture animations of one model occurrence ([] if none)."""
    objects = {}
    for e in occ.parent.walk_entries(T_TEXANIM):
        for oid, ptr in img.read_file_header(e.addr).objects():
            objects.setdefault(oid, ptr)
    if not objects:
        return []
    me = next(occ.parent.walk_entries(T_MATINFO), None)
    if me is not None:
        a = img.read_file_header(me.addr).ptrs[0]
        for k in range(img.u8(a + 1)):
            rec = a + 4 + 12 * k
            if img.u16(rec) == occ.model_id:
                oid = img.u16(rec + 8)
                return read_texanims(img, objects[oid]) if oid in objects else []
        return []
    return read_texanims(img, next(iter(objects.values()))) if len(objects) == 1 else []


def _uv_masks(mesh, textures):
    """Per texture index: boolean texel mask of where the model's polygons sample it."""
    masks = {}
    for g in mesh.groups:
        for _v, uvs, mat, _c in g["faces"]:
            if uvs is None or mat < 0 or mat >= len(textures) or textures[mat] is None:
                continue
            t = textures[mat]
            m = masks.setdefault(mat, Image.new("L", (t.width, t.height), 0))
            pts = [(float(g["uvs"][i][0] - t.u_off), float(g["uvs"][i][1] - t.v_off)) for i in uvs]
            dr = ImageDraw.Draw(m)
            for tri in ([(0, 1, 2), (1, 3, 2)] if len(pts) == 4 else [(0, 1, 2)]):
                dr.polygon([pts[k] for k in tri], fill=255)
    return {k: np.array(v) > 0 for k, v in masks.items()}


def _region(t, x, y, w, h):
    """Texel block of a rect given in VRAM words/lines, or None if it falls outside."""
    p = t.ppw
    if x < 0 or y < 0 or (x + w) * p > t.width or y + h > t.height:
        return None
    return t.rgba[y:y + h, x * p:(x + w) * p]


def _target_texture(textures, masks, x, y, w, h, frames):
    """Field engine: the texture whose polygons cover the target rect; if several do,
    the one whose content there looks most like the frames."""
    best, best_key = None, None
    for k, t in enumerate(textures):
        if t is None or k not in masks or t.ppw != frames[0][1]:
            continue
        reg = _region(t, x, y, w, h)
        if reg is None:
            continue
        cov = masks[k][y:y + h, x * t.ppw:(x + w) * t.ppw].mean()
        if cov < 0.3:
            continue
        diff = min(np.abs(reg[..., :3].astype(np.float32) - f[..., :3]).mean() for f, _p in frames)
        key = (-round(float(cov), 1), diff)
        if best_key is None or key < best_key:
            best, best_key = k, key
    return best


def animate_textures(mesh, textures, anims, field_engine):
    """Texture images for every frame of every animation.

    textures: uncropped Texture list (with .ppw), as ModelOccurrence.textures() returns.
    Returns [(anim index, frame index, texture index, rgba), ...]; each rgba is the whole
    (uncropped) texture with that frame pasted in."""
    masks = None
    out = []
    for ai, anim in enumerate(anims):
        src = textures[anim.tex_id] if anim.tex_id < len(textures) else None
        if src is None:
            continue
        for x, y, w, h, srcs in anim.rects:
            # a source may run a few lines past the bottom of its texture (into the next
            # TIM down in VRAM, e.g. Gigan Octopus): copy the part that is inside
            h2 = min([h] + [src.height - sy for _sx, sy in srcs])
            if h2 < h:
                h = max(h2, 0)
            frames = [(_region(src, sx, sy, w, h), src.ppw) for sx, sy in srcs] if h else []
            if not frames or any(f is None for f, _p in frames):
                continue
            if field_engine:
                if masks is None:
                    masks = _uv_masks(mesh, textures)
                k = _target_texture(textures, masks, x, y, w, h, frames)
            else:
                k = anim.tex_id
            if k is None or _region(textures[k], x, y, w, h) is None:
                continue
            p = textures[k].ppw
            for fi, (f, _p) in enumerate(frames):
                rgba = textures[k].rgba.copy()
                rgba[y:y + h, x * p:(x + w) * p] = f
                out.append((ai, fi, k, rgba))
    return out
