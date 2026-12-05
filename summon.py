"""
Summons (eidolons) and other models stored in the spell animations (FF9.IMG directory 13).

Directory 13 is a type-3 directory: a table of u16 sector offsets (0xFFFF = file not on
this disc), one per spell animation (511, numbered as in Hades Workshop). A spell file
starts with a header sector:

    u16 chunk count
    per chunk: u16 index, u16 entry count,
               per entry: u8 id, u8 info, u16 size in sectors
                          (+ u16 extra sectors after entry id 2 of chunk 0)

and the entries follow one after another, sector aligned. In chunk 0, entries 0/1 are the
effect textures (VRAM rects + palettes), 3 is the effect's MIPS code, 9 sound, and for
spells that show a creature:

  entry 4: u16 header size, u16 animation count, u16 texture count, u16 palette count,
           u32 pixel bytes, u32 palette bytes, u32, u32, u16 tpage[texture count] (padded),
           u16 clut[palette count] (padded), ..., u32 animation offsets at
           header size - 4 * count (relative to entry 5, plus the header size);
           then the pixels (one 128x128 8-bit texture per material) and the palettes
           (256 colours each)
  entry 5: the model, in the same format as the battle models (bones, polygon groups,
           face material = texture index), followed by its animations (battle format).
"""
import hashlib
import os
import re
import struct

import numpy as np

import exporters
from ff9img import (SECTOR, FormatError, Texture, anim_bone_count, mesh_hash,
                    psx_color_to_rgba, read_animation, read_model)

SPELL_DIR = 13
HERE = os.path.dirname(os.path.abspath(__file__))


def spell_files(img):
    """{spell animation number: (address, size or None)} for the files on this disc."""
    if SPELL_DIR >= len(img.dirs) or img.dirs[SPELL_DIR]["type"] != 3:
        return {}
    d = img.dirs[SPELL_DIR]
    base = d["info_sector"] * SECTOR
    offs = [img.u16(base + 2 * i) for i in range(d["file_count"] + 1)]
    out = {}
    for i in range(d["file_count"]):
        if offs[i] == 0xFFFF:
            continue
        nxt = next((o for o in offs[i + 1:] if o != 0xFFFF), None)
        out[i] = ((d["first_sector"] + offs[i]) * SECTOR,
                  (nxt - offs[i]) * SECTOR if nxt is not None else None)
    return out


def spell_chunks(img, start):
    """[(chunk index, [entry dict(id, info, sectors, addr)])]"""
    n = img.u16(start)
    if n == 0 or n > 64:
        raise FormatError("bad spell header")
    p, size, out = start + 2, 1, []
    for _ in range(n):
        idx, cnt = struct.unpack_from("<HH", img.buf, p)
        p += 4
        if cnt > 128:
            raise FormatError("bad spell chunk")
        ents = []
        for _ in range(cnt):
            eid, info, sz = struct.unpack_from("<BBH", img.buf, p)
            p += 4
            ents.append(dict(id=eid, info=info, sectors=sz, addr=start + SECTOR * size))
            size += sz
            if eid == 2 and idx == 0:
                size += img.u16(p)
                p += 2
        out.append((idx, ents))
    return out


def load_spell_names():
    """Spell animation names (Hades Workshop): {number: name}."""
    p = os.path.join(HERE, "spell_animation_names.tsv")
    names = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or line.startswith("id\t"):
                    continue
                k, v = line.rstrip("\n").split("\t")
                names[int(k)] = v
    return names


class SpellModel:
    """A model found in a spell file: mesh, textures, animations (with raw bytes for
    de-duplication)."""

    def __init__(self, spell, chunk, mesh, textures, anims):
        self.spell, self.chunk = spell, chunk
        self.mesh, self.textures, self.anims = mesh, textures, anims


def read_spell_model(img, spell, chunk, e4, e5):
    hs, na, nt, nc, pix, pal = struct.unpack_from("<HHHHII", img.buf, e4["addr"])
    if not (0x20 <= hs < SECTOR and na < 64 and 0 < nt <= 16 and nc <= 16
            and pix == nt * 128 * 128 and pal == nc * 512):
        raise FormatError("unexpected spell model header")
    mesh = read_model(img, e5["addr"])
    nb = len(mesh.bones)
    pixels = np.frombuffer(img.buf, np.uint8, pix, e4["addr"] + hs).reshape(nt, 128, 128)
    cluts = np.frombuffer(img.buf, "<u2", pal // 2, e4["addr"] + hs + pix).reshape(nc, 256)
    textures = [Texture(psx_color_to_rgba(cluts[min(i, nc - 1)])[pixels[i]], 0, 0, ppw=2)
                for i in range(nt)]
    anims = []
    limit = e5["sectors"] * SECTOR
    for k in range(na):
        off = img.u32(e4["addr"] + hs - 4 * na + 4 * k) - hs
        if not 0 < off < limit:
            continue
        addr = e5["addr"] + off
        try:
            if anim_bone_count(img, addr, limit - off) != nb:
                continue
            a = read_animation(img, addr, spell * 100 + k, nb)
        except (FormatError, struct.error, IndexError, ValueError):
            continue
        digest = hashlib.sha1(a.root_loc.tobytes() + a.quats.tobytes()).hexdigest()
        anims.append((k, a, digest))
    return SpellModel(spell, chunk, mesh, textures, anims)


def find_spell_models(img):
    """Every model stored in a spell file on this disc: [SpellModel]."""
    out = []
    for spell, (start, _size) in sorted(spell_files(img).items()):
        try:
            chunks = spell_chunks(img, start)
        except (FormatError, struct.error, IndexError):
            continue
        for ci, (_idx, ents) in enumerate(chunks):
            e4 = next((e for e in ents if e["id"] == 4), None)
            e5 = next((e for e in ents if e["id"] == 5), None)
            if e4 is None or e5 is None:
                continue
            try:
                out.append(read_spell_model(img, spell, ci, e4, e5))
            except (FormatError, struct.error, IndexError, ValueError):
                continue
    return out


# Models used by several unrelated spells, named after what they show: the figure
# that the enemies' Death spells and Grand Cross summon.
MODEL_NAMES = {431: "Death"}


def base_name(spell_name):
    """'Shiva (Full)' -> 'Shiva', 'Ark (Short)' -> 'Ark-Short', '[Ozma-Death]' -> 'Ozma-Death'."""
    name = re.sub(r"\s*\(Full\)$", "", spell_name or "")
    name = re.sub(r"\s*\(Short\)$", "-Short", name)
    return name.strip("[] ")


def group_spell_models(models, names):
    """Merge the spell models that share mesh and textures (e.g. the four Carbuncles,
    Fenrir's two forms, Phoenix and Rebirth Flame) into one model each with all of their
    distinct animations. Returns [dict(id, name, spells, mesh, textures, clips)] where
    clips are [(clip name, Animation)]."""
    groups = {}
    for m in models:
        th = hashlib.sha1(b"".join(t.rgba.tobytes() for t in m.textures)).hexdigest()
        key = (mesh_hash(m.mesh), th)
        g = groups.setdefault(key, dict(id=m.spell, spells=[], mesh=m.mesh,
                                        textures=m.textures, clips=[], seen=set()))
        g["id"] = min(g["id"], m.spell)
        g["spells"].append(m.spell)
        label = re.sub(r"[^A-Za-z0-9]+", "_", names.get(m.spell, f"Spell_{m.spell:03d}").strip("[] "))
        label = re.sub(r"_Full$", "", label.strip("_"))
        for k, a, digest in m.anims:
            if digest in g["seen"]:
                continue
            g["seen"].add(digest)
            g["clips"].append((f"{label}_{k:02d}", a))
    out = []
    for g in groups.values():
        spell_names = [base_name(names.get(s, "")) for s in sorted(g["spells"])]
        first = spell_names[0] or f"Spell_{g['id']:03d}"
        if len(set(spell_names)) > 1:
            # common stem: "Carbuncle-Ruby", "Carbuncle-Pearl" -> "Carbuncle"
            stems = {n.split("-")[0].strip() for n in spell_names}
            first = stems.pop() if len(stems) == 1 else first
        first = MODEL_NAMES.get(g["id"], first)
        out.append(dict(id=g["id"], name=first, spells=sorted(g["spells"]), mesh=g["mesh"],
                        textures=g["textures"], clips=g["clips"]))
    return sorted(out, key=lambda g: g["id"])


def _height(mesh, anim):
    """Vertical extent of the model in an animation's first frame."""
    mats = exporters.Pose(mesh, anim.root_loc[0], anim.quats[0]).world_matrices(mesh)
    ys = []
    for g in mesh.groups:
        P = g["positions"] * exporters.SCALE
        for i in range(0, len(P), 2):
            m = mats[int(g["vbone"][i])]
            ys.append(float(m[1, :3] @ P[i] + m[1, 3]))
    return (max(ys) - min(ys)) if ys else 0.0


def bind_clip(group):
    """Index of the clip whose first frame makes the static pose. The first clip, unless
    it starts mid-flight (Bahamut's first clips are a horizontal dive): then the clip
    whose first frame stands tallest, if that is over twice as tall."""
    clips = group["clips"]
    if len(clips) < 2:
        return 0
    heights = [_height(group["mesh"], a) for _c, a in clips]
    best = max(range(len(clips)), key=lambda i: heights[i])
    return best if heights[best] > 2 * heights[0] else 0
