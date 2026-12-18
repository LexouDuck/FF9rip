#!/usr/bin/env python3
"""
ff9rip - batch-rip 3D models from the PlayStation version of Final Fantasy IX.

Usage:
    python ff9rip.py DISC1.cue DISC2.cue DISC3.cue DISC4.cue -o out/
    python ff9rip.py "Disc 1.bin.ecm" "Disc 2.bin.ecm" ... -o out/
    python ff9rip.py FF9.IMG -o out/ --dirs world-map            (just the world map)
    python ff9rip.py FF9.IMG -o out/ --dirs party,enemies --only 152,285

Each model gets its own folder containing:
    <name>.gltf + .bin    skinned mesh, one animation per clip, using the PNG textures
    preview.glb           static, textures inside: the site's in-browser preview (one per folder)
    <name>.glb, .dae, .obj/.mtl, .blend   with --formats (COLLADA: all clips on one timeline;
                          OBJ: static mesh in the same pose; .blend: made by Blender)
    <name>_texNN.png      textures
plus a manifest.tsv in the output folder.
"""
import argparse
import hashlib
import os
import re
import struct
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ff9img  # noqa: E402
from ff9img import (DIRECTORY_NAMES, KIND_FPS, FF9Img, FormatError,  # noqa: E402
                    anim_bone_count, animation_fps, crop_textures, enumerate_models, mesh_hash,
                    read_animation, read_model, texture_hash)
import exporters  # noqa: E402
import battlescene  # noqa: E402
import worldmap  # noqa: E402
import texanim  # noqa: E402
import summon  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402
import static_export  # noqa: E402
from riplib import discimage  # noqa: E402
from riplib import export as riplib_export  # noqa: E402
from riplib import cli  # noqa: E402
from riplib.blend import BlendJobs  # noqa: E402
from riplib.log import Log  # noqa: E402

MODEL_DIRS = (3, 4, 7, 8, 10)
# names accepted by --dirs, besides the directory numbers
DIR_ALIASES = {
    "world-models": 3, "field": 4, "battle-scenes": 6, "enemies": 7, "weapons": 8,
    "party": 10, "world-map": 12, "summons": 13,
}
DIR_ALIASES.update({"world": 3, "scenes": 6, "battle-backgrounds": 6, "enemy": 7, "weapon": 8,
                    "worldmap": 12, "world_map": 12, "battle_scenes": 6, "summon": 13,
                    "spells": 13})


def parse_dirs(spec):
    out = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part.isdigit():
            out.append(int(part))
        elif part in DIR_ALIASES:
            out.append(DIR_ALIASES[part])
        else:
            raise SystemExit(f"--dirs: unknown category '{part}' (use numbers or: "
                             + ", ".join(k for k in DIR_ALIASES if "_" not in k) + ")")
    return out

READ_ERRORS = (FormatError, struct.error, ValueError, IndexError)


# --------------------------------------------------------------------------- names

def read_tsv(path):
    """Rows of a TSV file as dicts; lines starting with '#' are comments."""
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() and not line.startswith("#")]
    header = lines[0].split("\t") if lines else []
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def write_tsv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]).replace("\t", " ") for k in keys) + "\n")


def load_names():
    models, anims = {}, {}
    p = os.path.join(HERE, "model_names.tsv")
    if os.path.exists(p):
        for r in read_tsv(p):
            models[int(r["id"])] = (r["geo_code"], r["name"])
    p = os.path.join(HERE, "animation_names.tsv")
    if os.path.exists(p):
        for r in read_tsv(p):
            anims[int(r["id"])] = r["name"]
    return models, anims


def folder_names(items):
    """Folder name for each (category, id, name): the name alone, without the ID prefix the
    files carry. If one name belongs to several IDs in the same category, all of them get
    the ID as a suffix (e.g. SouthGate_Worker_0189), so the result doesn't depend on the
    order in which models are found. Unnamed items fall back to '<fallback>_<id>'."""
    import collections
    users = collections.defaultdict(set)
    for cat, ident, name, _fallback, _width in items:
        if name:
            users[(cat, safe(name))].add(ident)
    out = {}
    for cat, ident, name, fallback, width in items:
        if not name:
            out[(cat, ident)] = f"{fallback}_{ident:0{width}d}"
        elif len(users[(cat, safe(name))]) > 1:
            out[(cat, ident)] = f"{safe(name)}_{ident:0{width}d}"
        else:
            out[(cat, ident)] = safe(name)
    return out


# Output layout: output_layout.tsv (or --layout FILE) gives, for each model / battle scene /
# spell model / world map (kind + game ID), the folder and the file name to write. Anything
# not listed goes where the automatic layout below puts it. --layout none: automatic only.
LAYOUT_FILE = os.path.join(HERE, "output_layout.tsv")
LAYOUT = {}


def load_layout(path):
    if not path or path == "none":
        return {}
    if not os.path.exists(path):
        sys.exit(f"layout file not found: {path}")
    out = {}
    for r in read_tsv(path):
        out[(r["kind"], int(r["id"]))] = (r["folder"].strip("/"), r["file"])
    return out


def place(kind, ident, folder, base, vno=0):
    """(folder relative to the output root, file base name) for an exported item: from the
    layout file if it lists it, else the automatic ones. Extra versions (vno > 0) get _v2…
    on the file name (and on the folder, in the automatic layout)."""
    entry = LAYOUT.get((kind, ident))
    if entry:
        folder, base = entry
    elif vno:
        folder += f"_v{vno + 1}"
    return folder, base + (f"_v{vno + 1}" if vno else "")


# Output category folders. Party models (directory 10) are split into the battle models
# (PARTY_BATTLE) and the party members' field models stored next to them (PARTY_FIELD).
OUTPUT_FOLDERS = {3: "WORLD", 4: "FIELD", 7: "ENEMY", 8: "WEAPON", 10: "PARTY_FIELD"}
SCENES_FOLDER = "BG_BATTLE"
WORLD_MAP_FOLDER = "WORLDMAP"
SUMMON_FOLDER = "SUMMON"      # eidolons, from the spell animations (directory 13)
SPELL_FOLDER = "SPELL"        # other models found in spell animations
EIDOLONS = ("Shiva", "Ifrit", "Ramuh", "Atomos", "Odin", "Leviathan", "Bahamut", "Ark",
            "Carbuncle", "Fenrir", "Phoenix", "Madeen", "Alexander")


def model_location(directory, name):
    """(category folder, model folder name) for a model. The folder name drops the prefix
    its category already says (Enemy_Goblin -> ENEMY/Goblin, Weapon_Hammer ->
    WEAPON/Hammer, Battle_TranceVivi -> PARTY_BATTLE/Vivi_Trance); the files keep it."""
    top = OUTPUT_FOLDERS.get(directory, f"dir{directory:02d}")
    if not name:
        return top, None
    full = safe(name)
    n = full
    if directory == 7:
        n = n.removeprefix("Enemy_")
    elif directory == 8:
        n = n.removeprefix("Weapon_")
    elif directory == 10 and n.startswith("Battle_"):
        top = "PARTY_BATTLE"
        n = n.removeprefix("Battle_")
        if n.startswith("Trance") and len(n) > len("Trance"):
            n = n[len("Trance"):] + "_Trance"
    return top, n or full


def safe(s):
    s = re.sub(r"[^\w\-]+", "_", s).strip("_")
    return s or "unnamed"


def open_game(path, tmpdir):
    """FF9Img for FF9.IMG itself, or for a disc image holding it (.cue, .bin, .iso, .bin.ecm,
    or a .cue whose .bin is only there as .bin.ecm; read through riplib.discimage). FF9.IMG
    is copied out of a disc image into tmpdir."""
    with open(path, "rb") as f:
        if f.read(4) == b"FF9 ":
            return FF9Img(path)
    try:
        disc = discimage.open_image(path, tmpdir)
    except (OSError, discimage.DiscError) as e:
        raise SystemExit(f"error: {e}")
    try:
        dest = os.path.join(tmpdir, safe(os.path.basename(path)) + ".FF9.IMG")
        print(f"  extracting FF9.IMG from {os.path.basename(path)} ...", flush=True)
        disc.extract("FF9.IMG", dest)
    except FileNotFoundError:
        raise SystemExit(f"{path}: no FF9.IMG on this disc - is it Final Fantasy IX?")
    finally:
        disc.close()            # frees the ~700 MB of a decoded .ecm
    return FF9Img(dest)


# --------------------------------------------------------------------------- animation matching

def split_code(code):
    """'GEO_NPC_F1_BBA' -> ('NPC', 'F', '1', 'BBA');  'ANH_NPC_F0_BBA_IDLE' -> same + rest."""
    if not code:
        return None
    p = code.split("_")
    if len(p) < 4 or len(p[2]) < 2:
        return None
    return p[1], p[2][0], p[2][1:], p[3]


def anim_owner_exact(anim_name, geo_code):
    if not anim_name or not geo_code:
        return False
    stem = "ANH_" + geo_code[4:]
    return anim_name == stem or anim_name.startswith(stem + "_")


def anim_owner_loose(anim_name, geo_code):
    """Same class, kind and code but another variant number (e.g. NPC_F1_BBA uses NPC_F0_BBA anims)."""
    a, g = split_code(anim_name), split_code(geo_code)
    return bool(a and g and a[0] == g[0] and a[1] == g[1] and a[3] == g[3])


# Party battle clips (ANH_MAIN_B0_<character>_<slot>) use fixed motion slots; the slot
# numbers and meanings are Memoria's BattlePlayerCharacter.PlayerMotionNum table.
PARTY_MOTIONS = {
    "000": "IDLE_NORMAL", "022": "IDLE_DYING", "300": "DAMAGE1", "310": "DAMAGE2",
    "033": "DISABLE", "020": "GET_UP_DYING", "032": "GET_UP_DISABLE", "002": "DOWN_DYING",
    "023": "DOWN_DISABLE", "011": "IDLE_CMD", "001": "NORMAL_TO_CMD", "021": "DYING_TO_CMD",
    "400": "IDLE_TO_DEF", "401": "DEFENCE", "402": "DEF_TO_IDLE", "410": "COVER",
    "420": "AVOID", "430": "ESCAPE", "500": "WIN", "501": "WIN_LOOP", "100": "SET",
    "101": "RUN", "102": "RUN_TO_ATTACK", "103": "ATTACK", "104": "BACK",
    "105": "ATK_TO_NORMAL", "200": "IDLE_TO_CHANT", "201": "CHANT", "202": "MAGIC",
    "040": "STEP_FORWARD", "050": "STEP_BACK", "210": "ITEM1", "010": "CMD_TO_NORMAL",
    "220": "SPECIAL1",
}


# Character-specific party clips outside the motion-slot table. Freya's Jump replaces her
# IDLE_TO_CHANT / CHANT / MAGIC motions (Memoria SFX.cs).
PARTY_SPECIAL = {"011_110": "JUMP_START", "011_111": "JUMP_AIRBORNE", "011_112": "JUMP_ATTACK"}

_labels = None


def animation_labels():
    """Hades Workshop's hand-made animation labels (animation_labels.tsv): name -> label."""
    global _labels
    if _labels is None:
        p = os.path.join(HERE, "animation_labels.tsv")
        _labels = {r["name"]: r["label"] for r in read_tsv(p)} if os.path.exists(p) else {}
    return _labels


def label_suffix(label):
    """'Goblin Punch 1' -> 'Goblin_Punch_1', "Devil’s Bell 1" -> 'Devils_Bell_1'."""
    label = re.sub(r"[’'.,!?]", "", label)
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def display_name(code):
    """Clip name: animation names that end in a number get what the number means.
    'ANH_MAIN_B0_001_103' -> 'ANH_MAIN_B0_001_103_ATTACK' (party motion slot),
    'ANH_MON_B3_001_030' -> 'ANH_MON_B3_001_030_Goblin_Punch_1' (Hades Workshop label).
    Other names are unchanged."""
    m = re.fullmatch(r"ANH_MAIN_B0_(\d{3})_(\d{3})", code or "")
    if m:
        special = PARTY_SPECIAL.get(f"{m.group(1)}_{m.group(2)}")
        if special or m.group(2) in PARTY_MOTIONS:
            return f"{code}_{special or PARTY_MOTIONS[m.group(2)]}"
    if code and re.search(r"_\d{3}$", code):
        label = label_suffix(animation_labels().get(code, ""))
        if label and not re.fullmatch(r"[\d_]+|Dummy(_\d+)?", label):
            return f"{code}_{label}"
    return code


def order_clips(anims, bind):
    """Bind-pose clip first (importers such as Blender activate the first clip, which
    then matches the mesh's default pose), the rest alphabetically."""
    rest = sorted((a for a in anims if a is not bind), key=lambda a: a["name"])
    return ([bind] if bind is not None else []) + rest


def _misordered_dummy(dummy, others):
    """True if a '_B'/'_P' dummy clip was authored for a different bone order than the
    model has: most of its bone rotations appear in one of the model's real clips, but on
    other bones. (The field airships' _B clips: posed with them, the propellers and
    ailerons get each other's rotations and scatter.)"""
    qd = dummy["anim"].quats[0]
    n = len(qd) - 1
    if n < 3:
        return False

    def close(a, b):
        return abs(float(np.dot(a, b))) > 0.999

    for o in others:
        for qo in o["anim"].quats:
            if len(qo) != len(qd):
                break
            elsewhere = sum(1 for i in range(1, len(qd)) if not close(qd[i], qo[i])
                            and any(close(qd[i], qo[j]) for j in range(1, len(qd)) if j != i))
            if elsewhere >= 0.75 * n:
                return True
    return False


def choose_bind_anim(anims):
    """Prefer an idle/standing animation for the static pose. A '_B'/'_P' dummy clip
    (Hades Workshop: "Dummy B"/"Dummy P") is a good neutral pose for most props, but is
    skipped when it was authored for another bone order (see _misordered_dummy)."""
    def dummy(a):
        return re.search(r"_[BP]$", (a["code"] or "").upper()) is not None

    real = [a for a in anims if not dummy(a)]
    usable = [a for a in anims if not (dummy(a) and real and _misordered_dummy(a, real))]

    def score(a):
        n = (a["code"] or "").upper()
        if "IDLE" in n:
            return 0
        if re.search(r"_000$", n):
            return 1
        if n.endswith("_B") or "STAND" in n:
            return 2
        return 3
    return min(usable, key=lambda a: (score(a), a["anim"].id)) if usable else None


# --------------------------------------------------------------------------- collection

class Variant:
    def __init__(self, mesh, textures, occ):
        self.mesh = mesh
        self.textures = textures
        self.occurrences = [occ]


class ModelGroup:
    """All occurrences of one model ID in one archive directory, split into variants
    that differ in geometry or (cropped) textures."""

    def __init__(self, directory, model_id):
        self.directory = directory
        self.model_id = model_id
        self.variants = {}          # (mesh hash, texture hash) -> Variant
        self.occurrences = []
        self.sources = set()
        self.skeleton = None


def collect(images, dirs, only):
    groups = {}
    for label, img in images:
        for d in dirs:
            n = 0
            for occ in enumerate_models(img, d):
                if only and occ.model_id not in only:
                    continue
                try:
                    mesh = read_model(img, occ.addr)
                except READ_ERRORS as e:
                    print(f"  ! dir {d} model {occ.model_id}: unreadable ({e})")
                    continue
                try:
                    tex = crop_textures(mesh, occ.textures())
                except READ_ERRORS:
                    tex = None
                has_tex = bool(tex) and any(t is not None for t in tex)
                grp = groups.setdefault((d, occ.model_id), ModelGroup(d, occ.model_id))
                grp.occurrences.append(occ)
                grp.sources.add(label)
                if grp.skeleton is None:
                    grp.skeleton = tuple(mesh.bones)
                mh = mesh_hash(mesh)
                key = (mh, texture_hash(tex) if has_tex else None)
                if not has_tex:
                    # untextured sighting of a mesh we already have with textures: just merge
                    same = next((k for k in grp.variants if k[0] == mh), None)
                    if same:
                        grp.variants[same].occurrences.append(occ)
                        n += 1
                        continue
                if key in grp.variants:
                    grp.variants[key].occurrences.append(occ)
                else:
                    if has_tex:  # replace a previously untextured variant of the same mesh
                        grp.variants.pop((mh, None), None)
                    grp.variants[key] = Variant(mesh, tex if has_tex else None, occ)
                n += 1
            print(f"  {label}: directory {d:2d} ({DIRECTORY_NAMES.get(d, '?')}): {n} model occurrences", flush=True)
    groups = merge_directories(groups)
    for grp in groups.values():
        prune_variants(grp)
    return list(groups.values())


# When a model ID is stored in several directories (Marcus, Baku, Blank, Cinna are in both
# the world and the field directories, the world copy with a few of the clips), it is one
# model: the groups are merged, so it is exported once with all of its clips. The first
# directory in this order names the category.
MERGE_PREFERENCE = (4, 10, 3, 7, 8)


def merge_directories(groups):
    by_id = {}
    for (d, mid), grp in groups.items():
        by_id.setdefault(mid, []).append(grp)
    out = {}
    for mid, grps in by_id.items():
        grps.sort(key=lambda g: MERGE_PREFERENCE.index(g.directory)
                  if g.directory in MERGE_PREFERENCE else len(MERGE_PREFERENCE))
        main = grps[0]
        for other in grps[1:]:
            main.occurrences.extend(other.occurrences)
            main.sources |= other.sources
            for key, var in other.variants.items():
                if key in main.variants:
                    main.variants[key].occurrences.extend(var.occurrences)
                elif key[1] is None and any(k[0] == key[0] for k in main.variants):
                    same = next(k for k in main.variants if k[0] == key[0])
                    main.variants[same].occurrences.extend(var.occurrences)
                else:
                    main.variants[key] = var
        out[(main.directory, mid)] = main
    return out


def texture_completeness(var):
    used = {mat for g in var.mesh.groups for _v, uv, mat, _c in g["faces"] if uv is not None}
    tex = var.textures or []
    return sum(1 for m in used if m < len(tex) and tex[m] is not None)


def prune_variants(grp):
    """Drop variants whose texture lookup only partly succeeded (some fields load a
    model without all of its texture pages); keep the most complete ones per mesh."""
    best = {}
    for (mh, _th), var in grp.variants.items():
        best[mh] = max(best.get(mh, -1), texture_completeness(var))
    kept = {}
    for key, var in grp.variants.items():
        if texture_completeness(var) == best[key[0]]:
            kept[key] = var
        else:
            # merge its occurrences (for animations) into a kept variant of the same mesh
            target = next(v for k, v in grp.variants.items()
                          if k[0] == key[0] and texture_completeness(v) == best[key[0]])
            target.occurrences.extend(var.occurrences)
    grp.variants = kept


def gather_animations(grp, model_names, anim_names, skeleton_by_geo):
    """Animations for a model, by decreasing confidence:
       1. named for this exact model          (ANH_MON_B3_001_* for GEO_MON_B3_001)
       2. named for a sibling variant          (ANH_NPC_F0_BBA_* for GEO_NPC_F1_BBA), same bone
          count and, if the sibling's model is known, the same bone hierarchy
       3. stored next to the model and authored for an identical skeleton (e.g. Trance forms)"""
    geo = model_names.get(grp.model_id, (None, None))[0]
    nb = len(grp.skeleton)
    found = {}
    for occ in grp.occurrences:
        for aid, addr, size in occ.animation_objects():
            found.setdefault(aid, (occ.img, addr, size))

    def bone_ok(img, addr, size):
        try:
            return anim_bone_count(img, addr, size) == nb
        except READ_ERRORS:
            return False

    parents = [p for _length, p in grp.skeleton]

    def hierarchy_ok(aid):
        # a sibling variant can have the same bone count but bones in another arrangement
        # (GEO_NPC_F2_MOG, the moogle child, vs the adult moogles): its clips would rotate
        # the wrong bones. Bone lengths may differ (male / female variants).
        owner = skeleton_by_geo.get("GEO_" + "_".join(anim_names[aid].split("_")[1:4]))
        return owner is None or [p for _length, p in owner] == parents

    tiers = [
        lambda aid, v: anim_owner_exact(anim_names.get(aid), geo),
        lambda aid, v: anim_owner_loose(anim_names.get(aid), geo) and bone_ok(*v) and hierarchy_ok(aid),
        lambda aid, v: bone_ok(*v) and (
            anim_names.get(aid) is None
            or skeleton_by_geo.get("GEO_" + "_".join(anim_names[aid].split("_")[1:4])) in (None, grp.skeleton)),
    ]
    for tier, accept in enumerate(tiers, 1):
        out = []
        for aid, v in sorted(found.items()):
            if not accept(aid, v):
                continue
            try:
                a = read_animation(v[0], v[1], aid, nb)
            except READ_ERRORS:
                continue
            code = anim_names.get(aid) or f"anim_{aid:05d}"
            out.append(dict(anim=a, code=code, name=display_name(code),
                            fps=animation_fps(anim_names.get(aid), grp.directory)))
        if out:
            return out, tier
    return [], 0


# --------------------------------------------------------------------------- export

def write_texture_animations(folder, base, var, geo, pretty):
    """One PNG per frame of each texture animation (blinks, mouth flaps): the model's
    texture with that frame pasted in, cropped like the base texture. A frame identical to
    the base texture or to a frame already written (e.g. the "open eyes" frame, or the
    blink, which reuses the close/open frames) is skipped. Returns (number of animations,
    number of PNGs written)."""
    textures = var.textures
    if not textures:
        return 0, 0
    occ = var.occurrences[0]
    try:
        anims = texanim.find_texanims(occ.img, occ)
        if not anims:
            return 0, 0
        full = occ.textures()
    except READ_ERRORS:
        return 0, 0
    if not full or len(full) != len(textures):
        return 0, 0
    # battle models copy within one texture; models played by the field engine (field and
    # world models, and party field models stored with the battle ones) paste the frames
    # into whichever texture draws that spot
    kind = geo.split("_")[2][:1] if geo and geo.count("_") >= 2 else ""
    battle = kind == "B" if kind else (occ.directory in (7, 8) or (pretty or "").startswith("Battle"))
    animated, seen, frames = set(), {}, 0
    for ai, fi, k, rgba in texanim.animate_textures(var.mesh, full, anims, field_engine=not battle):
        t = textures[k]
        if t is None:
            continue
        animated.add(ai)
        du, dv = t.u_off - full[k].u_off, t.v_off - full[k].v_off
        crop = np.ascontiguousarray(rgba[dv:dv + t.height, du:du + t.width])
        known = seen.setdefault(k, {hashlib.sha1(np.ascontiguousarray(t.rgba).tobytes()).digest()})
        digest = hashlib.sha1(crop.tobytes()).digest()
        if digest in known:
            continue
        known.add(digest)
        Image.fromarray(crop, "RGBA").save(
            os.path.join(folder, f"{base}_tex{k:02d}_anim{ai}_frame{fi:02d}.png"), optimize=True)
        frames += 1
    return len(animated), frames


def write_model_files(folder, base, mesh, textures, anims, args, extras, bind=None):
    """Write <base>.gltf/.bin and .glb (+ .obj/.mtl, .dae, textures) for a skinned model posed in its
    bind clip (chosen by choose_bind_anim unless given). Returns (bind clip or None,
    primitives, ordered clips, fps string)."""
    if bind is None:
        bind = choose_bind_anim(anims)
    if args.rest_pose:
        bind = None
    anims = order_clips(anims, bind if bind is not None else choose_bind_anim(anims))
    if bind is not None:
        pose = exporters.Pose(mesh, bind["anim"].root_loc[0], bind["anim"].quats[0])
    else:
        pose = exporters.Pose(mesh)
    mats = pose.world_matrices(mesh)
    prims = exporters.build_geometry(mesh, textures, mats)
    if not prims:
        raise FormatError("no polygons")
    if args.fps:
        anims = [dict(a, fps=args.fps) for a in anims]
    fps = ",".join(str(f) for f in sorted({a["fps"] for a in anims})) or "-"
    extras = dict(extras, bind_pose=bind["name"] if bind else "rest")
    # .gltf + .bin using the PNGs next to it (what goes in the upload zip), and a .glb with
    # the textures inside (the site's in-browser preview; see prune_preview_glbs)
    model = exporters.to_model(base, mesh, prims, textures, pose, mats, anims, extras)
    write_formats(folder, model, args, exporters.to_model(base, mesh, prims, textures, pose, mats, [], extras,
                                                          static=True))
    return bind, prims, anims, fps, model


def export_variant(grp, var, vno, anims, tier, outdir, model_names, args, location):
    d, mid = grp.directory, grp.model_id
    top, folder_name = location
    geo, pretty = model_names.get(mid, (None, None))
    base = f"{mid:04d}_{safe(pretty)}" if pretty else f"{mid:04d}_{DIRECTORY_NAMES.get(d, 'dir' + str(d))}_model"
    rel, base = place("model", mid, f"{top}/{folder_name}", base, vno)
    folder = os.path.join(outdir, rel)
    os.makedirs(folder, exist_ok=True)

    mesh, textures = var.mesh, var.textures
    bind, prims, anims, fps, model = write_model_files(
        folder, base, mesh, textures, anims, args,
        dict(model_id=mid, geo_code=geo, name=pretty, directory=d))
    tex_anims, tex_frames = write_texture_animations(folder, base, var, geo, pretty)
    stats = dict(model.stats(), tex_anims=tex_anims)
    args.log.model(f"{os.path.relpath(folder, outdir).replace(os.sep, '/')}/{base}",
                   geo or f"dir{d:02d}/{mid:04d}", stats)
    return dict(folder=os.path.relpath(folder, outdir).replace(os.sep, "/"), model_id=mid,
                geo_code=geo or "", name=pretty or "", directory=d,
                category=DIRECTORY_NAMES.get(d, ""), variant=vno + 1, bones=len(mesh.bones),
                triangles=sum(len(p["tris"]) for p in prims),
                textures=len({p["material"] for p in prims if p["material"] >= 0}),
                animations=len(anims), anim_match=["none", "exact", "variant", "skeleton"][tier],
                bind_pose=bind["name"] if bind else "rest", fps=fps, texture_anims=tex_anims,
                texture_frames=tex_frames,
                occurrences=len(var.occurrences), sources=",".join(sorted(grp.sources)))


# --------------------------------------------------------------------------- battle scenes

def load_scene_names():
    p = os.path.join(HERE, "battle_scene_names.tsv")
    return {int(r["id"]): (r["code"], r["name"]) for r in read_tsv(p)} if os.path.exists(p) else {}


def write_formats(folder, model, args, preview=None):
    """The files --formats asks for, and the textures, of a riplib model, and its preview
    <name>_preview.glb (static, textures inside: `preview`, else the model itself)."""
    riplib_export.write_model(folder, model, cli.formats(args), blend=args.blends)
    if not args.no_glb:
        riplib_export.write_glb(folder, preview or model, embed_textures=True, name=model.name + PREVIEW_SUFFIX)


def export_static(model, folder, args):
    os.makedirs(folder, exist_ok=True)
    out = static_export.to_model(model)
    write_formats(folder, out, args)
    return out


def export_battle_scenes(images, out, args):
    import hashlib
    names = load_scene_names()
    seen, rows, failures = {}, [], 0
    found = []
    for label, img in images:
        for sid, blk in battlescene.enumerate_scenes(img):
            h = hashlib.sha1()
            for t in (battlescene.T_BATTLE_SCENE, ff9img.T_TIM):
                for e in blk.walk_entries(t):
                    hdr = img.read_file_header(e.addr)
                    h.update(bytes(img.buf[e.addr:hdr.end]))
            key = (sid, h.hexdigest())
            if key in seen:
                seen[key]["sources"].add(label)
                continue
            seen[key] = dict(sid=sid, img=img, blk=blk, sources={label})
            found.append(key)
    args.log.info(f"{len(found)} battle scenes to export")
    fnames = folder_names([("battle_scene", seen[k]["sid"], names.get(seen[k]["sid"], (None, None))[1],
                            "battle_scene", 3) for k in found])
    variants = {}
    for i, key in enumerate(found, 1):
        s = seen[key]
        sid = s["sid"]
        vno = variants.get(sid, 0)
        variants[sid] = vno + 1
        code, pretty = names.get(sid, (f"B{sid:03d}", None))
        base = f"{sid:03d}_{safe(pretty)}" if pretty else f"{sid:03d}_battle_scene"
        rel, base = place("scene", sid, f"{SCENES_FOLDER}/{fnames[('battle_scene', sid)]}", base, vno)
        try:
            _sid, model = battlescene.build_scene(s["img"], s["blk"], sid, base)
            folder = os.path.join(out, rel)
            written = export_static(model, folder, args)
            tris = sum(len(p["tris"]) for _o, ps in model.objects for p in ps)
            args.log.model(f"{rel}/{base}", code, written)
            rows.append(dict(folder=rel, scene_id=sid, code=code, name=pretty or "",
                             objects=len(model.objects), triangles=tris,
                             textures=len({m["slot"] for m in model.materials.values() if m["texture"] is not None}),
                             semi_transparent_materials=sum(1 for m in model.materials.values() if m["blend"]),
                             sources=",".join(sorted(s["sources"]))))
        except Exception as e:
            failures += 1
            args.log.fail(f"battle scene {sid}", e)
            if os.environ.get("FF9RIP_DEBUG"):
                traceback.print_exc()
    write_tsv(os.path.join(out, "battle_scenes.tsv"), rows)
    return len(rows), failures


# --------------------------------------------------------------------------- world map

def export_world_map(images, out, args):
    import hashlib
    found, seen = [], {}
    for label, img in images:
        try:
            files = worldmap.terrain_files(img)
            lib = worldmap.find_texture_library(img)
        except (FormatError, struct.error, IndexError):
            continue
        if not files or lib is None:
            continue
        fid, addr, fsize = files[0]   # the other file holds the same blocks, re-indexed
        h = hashlib.sha1(bytes(img.buf[addr:addr + fsize]))   # terrain + landmark packs
        n = img.u32(lib)
        h.update(bytes(img.buf[lib:lib + img.u32(lib + 4 + 4 * (n - 1)) + 0x2000]))
        key = h.hexdigest()
        if key in seen:
            seen[key]["sources"].add(label)
            continue
        seen[key] = dict(img=img, fid=fid, addr=addr, size=fsize, sources={label})
        found.append(key)
    rows, failures = [], 0
    for vno, key in enumerate(found):
        s = seen[key]
        folder_name, main_base = place("worldmap", s["fid"], f"{WORLD_MAP_FOLDER}/World_Map",
                                       f"{s['fid']}_World_Map", vno)
        folder = os.path.join(out, folder_name)
        try:
            vram = worldmap.world_vram(s["img"])
            landmarks = worldmap.assign_landmark_packs(s["img"], s["addr"], s["size"])
            for layer, suffix in ((0, ""), (1, "_alternate_blocks")):
                base = main_base + suffix
                args.log.debug(f"  {folder_name}/{base}: building ...")
                model = worldmap.build_world(s["img"], s["addr"], vram, layer, base, landmarks)
                written = export_static(model, folder, args)
                args.log.model(f"{folder_name}/{base}", f"world map file {s['fid']}" + (" (alternate blocks)" if layer else ""),
                               written)
                tris = sum(len(p["tris"]) for _o, ps in model.objects for p in ps)
                cells = sorted({o.split("_")[1] + "_" + o.split("_")[2] for o, _p in model.objects})
                rows.append(dict(folder=folder_name, file=base, layer=["main", "alternate"][layer],
                                 cells=len(cells), objects=len(model.objects), triangles=tris,
                                 textures=sum(1 for m in model.materials.values() if m["texture"] is not None),
                                 sources=",".join(sorted(s["sources"]))))
        except Exception as e:
            failures += 1
            args.log.fail("world map", e)
            if os.environ.get("FF9RIP_DEBUG"):
                traceback.print_exc()
    write_tsv(os.path.join(out, "world_map.tsv"), rows)
    return len(found), failures


def export_spell_models(images, out, args):
    """Summons and other models stored in the spell animations (see summon.py)."""
    names = summon.load_spell_names()
    models, sources = [], {}
    for label, img in images:
        for m in summon.find_spell_models(img):
            models.append(m)
            sources.setdefault(m.spell, set()).add(label)
    groups = summon.group_spell_models(models, names)
    items = []
    for g in groups:
        top = SUMMON_FOLDER if g["name"].split("-")[0].split(" ")[0] in EIDOLONS else SPELL_FOLDER
        items.append((top, g["id"], g["name"], "Spell", 3))
    fnames = folder_names(items)
    rows, failures = [], 0
    for g, (top, _i, _n, _f, _w) in zip(groups, items):
        rel, base = place("spell", g["id"], f"{top}/{fnames[(top, g['id'])]}", f"{g['id']:03d}_{safe(g['name'])}")
        folder = os.path.join(out, rel)
        try:
            os.makedirs(folder, exist_ok=True)
            anims = [] if args.no_anim else [
                dict(anim=a, code=clip, name=clip, fps=KIND_FPS["B"]) for clip, a in g["clips"]]
            bind, prims, anims, fps, model = write_model_files(
                folder, base, g["mesh"], g["textures"], anims, args,
                dict(spell_animations=g["spells"], name=g["name"]),
                bind=anims[summon.bind_clip(g)] if anims else None)
            rows.append(dict(folder=rel, spell_ids=",".join(map(str, g["spells"])),
                             name=g["name"], bones=len(g["mesh"].bones),
                             triangles=sum(len(p["tris"]) for p in prims),
                             textures=len({p["material"] for p in prims if p["material"] >= 0}),
                             animations=len(anims), bind_pose=bind["name"] if bind else "rest",
                             fps=fps, sources=",".join(sorted(set().union(
                                 *(sources.get(s, set()) for s in g["spells"]))))))
            args.log.model(f"{rel}/{base}", "spell " + ",".join(map(str, g["spells"])), model)
        except Exception as e:
            failures += 1
            args.log.fail(rel, e)
            if os.environ.get("FF9RIP_DEBUG"):
                traceback.print_exc()
    write_tsv(os.path.join(out, "summons.tsv"), rows)
    return len(groups), failures


PREVIEW = "preview.glb"
PREVIEW_SUFFIX = "_preview"            # <name>_preview.glb: <name>.glb is --formats glb's


def prune_preview_glbs(out):
    """The preview .glb files (static, textures inside) are only for The Models Resource,
    which shows one per submission: in each folder, the first one alphabetically becomes
    preview.glb (like the icons, the same name in every folder) and the others are deleted.
    The .gltf files keep every model."""
    for folder, _dirs, files in os.walk(out):
        glbs = sorted(f for f in files if f.endswith(PREVIEW_SUFFIX + ".glb"))
        if not glbs:
            continue
        os.replace(os.path.join(folder, glbs[0]), os.path.join(folder, PREVIEW))
        for f in glbs[1:]:
            os.remove(os.path.join(folder, f))


DUMPS = {"files": "the files of each disc image, FF9.IMG included"}


def dump(args, tmp):
    for i, path in enumerate(args.inputs):
        if not discimage.is_disc_image(path):
            args.log.info(f"{path}: not a disc image, no files to write")
            continue
        disc = discimage.open_image(path, tmp)
        try:
            cli.dump_disc_files(disc, os.path.join(cli.dump_folder(args.out, "files"), f"disc{i + 1}"), args.log.info)
        finally:
            disc.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="FF9.IMG files and/or disc images (.cue/.bin/.iso/.bin.ecm)")
    ap.add_argument("-o", "--out", default="ff9_models", help="output folder (default: ff9_models)")
    ap.add_argument("--no-glb", action="store_true",
                    help="don't write the preview.glb files")
    ap.add_argument("--all-glb", action="store_true",
                    help="keep a preview <name>_preview.glb for every model instead of one preview.glb per folder")
    ap.add_argument("--layout", default=LAYOUT_FILE,
                    help="output layout file (kind, id, folder, file), default output_layout.tsv; "
                         "'none' for the automatic layout")
    ap.add_argument("--dirs", default="3,4,6,7,8,10,12,13",
                    help="what to rip, by name or FF9.IMG directory number: world-models (3), field (4), "
                         "battle-scenes (6), enemies (7), weapons (8), party (10), world-map (12), summons (13). "
                         "Default: everything. E.g. --dirs world-map, or --dirs party,enemies")
    ap.add_argument("--only", default="",
                    help="comma-separated model IDs to rip (see model_names.tsv); when given, battle "
                         "scenes and the world map are skipped (default: all)")
    ap.add_argument("--fps", type=float, default=0,
                    help="override every clip's frame rate (default: from the clip's name - "
                         "battle 15, field 30, world map 20, as in the game)")
    cli.add_formats(ap)
    ap.add_argument("--no-anim", action="store_true", help="skip animations")
    ap.add_argument("--rest-pose", action="store_true",
                    help="use the raw rest pose instead of the first frame of an idle animation")
    cli.add_dump(ap, DUMPS)
    args = ap.parse_args()
    args.log = Log()
    args.blends = BlendJobs(log=args.log.info)
    global LAYOUT
    LAYOUT = load_layout(args.layout)

    dirs = parse_dirs(args.dirs)
    only = {int(x) for x in args.only.split(",") if x.strip()}
    model_names, anim_names = load_names()
    os.makedirs(args.out, exist_ok=True)

    dumps = cli.dump_kinds(args, DUMPS)
    with tempfile.TemporaryDirectory(prefix="ff9rip_") as tmp:
        if dumps:
            dump(args, tmp)
            return
        images = []
        for i, path in enumerate(args.inputs):
            args.log.info(f"opening {path}")
            img = open_game(path, tmp)
            images.append((f"disc{i + 1}" if len(args.inputs) > 1 else os.path.basename(path), img))

        groups = collect(images, [d for d in dirs if d in MODEL_DIRS], only)
        skeleton_by_geo = {model_names[g.model_id][0]: g.skeleton for g in groups if g.model_id in model_names}
        total = sum(len(g.variants) for g in groups)
        args.log.info(f"{len(groups)} models ({total} incl. texture variants) to export")
        rows, failures, i = [], 0, 0
        tops, items = {}, []
        for g in groups:
            top, name = model_location(g.directory, model_names.get(g.model_id, (None, None))[1])
            tops[g.directory, g.model_id] = top
            items.append((top, g.model_id, name, f"{DIRECTORY_NAMES.get(g.directory, 'dir')}_model", 4))
        fnames = folder_names(items)
        for grp in groups:
            anims, tier = ([], 0) if args.no_anim else gather_animations(grp, model_names, anim_names, skeleton_by_geo)
            for vno, var in enumerate(grp.variants.values()):
                i += 1
                try:
                    top = tops[grp.directory, grp.model_id]
                    row = export_variant(grp, var, vno, anims, tier, args.out, model_names, args,
                                         (top, fnames[(top, grp.model_id)]))
                    rows.append(row)
                except Exception as e:  # keep going on bad models
                    failures += 1
                    args.log.fail(f"dir {grp.directory} model {grp.model_id}", e)
                    if os.environ.get("FF9RIP_DEBUG"):
                        traceback.print_exc()
        if groups:
            write_tsv(os.path.join(args.out, "manifest.tsv"), rows)
        summary = [f"{len(rows)} models"]
        if 6 in dirs and not only:
            n, f = export_battle_scenes(images, args.out, args)
            failures += f
            summary.append(f"{n} battle scenes")
        if 12 in dirs and not only:
            n, f = export_world_map(images, args.out, args)
            failures += f
            summary.append(f"{n} world map{'s' if n != 1 else ''}")
        if 13 in dirs and not only:
            n, f = export_spell_models(images, args.out, args)
            failures += f
            summary.append(f"{n} summon/spell model{'s' if n != 1 else ''}")
        for _l, img in images:
            img.close()
    args.log.warnings += args.blends.run()
    if not args.no_glb and not args.all_glb:
        prune_preview_glbs(args.out)
    args.log.info(f"exported: {', '.join(summary)}")
    args.log.done(args.out)


if __name__ == "__main__":
    main()
