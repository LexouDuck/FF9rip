# ff9rip — batch model ripper for Final Fantasy IX (PS1)

Rips every 3D model from the PlayStation version of Final Fantasy IX into ready-to-upload
folders: one folder per model, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | skinned mesh, **every animation as a separate named clip**; uses the `_texNN.png` files next to it |
| `<name>.glb` | with `--formats glb`: the same as the glTF in one binary file |
| `<name>.dae` | with `--formats dae`: COLLADA 1.4.1: skinned mesh, skeleton, all animations on one timeline + `<animation_clip>` ranges |
| `<name>.obj` / `.mtl` | with `--formats obj`: static mesh in the same pose as the glTF/DAE bind pose |
| `<name>.blend` | with `--formats blend`: the glTF imported into Blender, saved (needs Blender: `--blender PATH`, on the PATH, or through `BLENDER`) |
| `<name>_texNN.png` | textures (shared by every format) |
| `<name>_texNN_animA_frameFF.png` | texture animation frames (blinks, mouth flaps…): texture NN with frame FF of animation A pasted in; duplicates skipped |

and a `manifest.tsv` listing every model (ID, internal code, name, triangle/texture/animation
counts, how the animations were matched, which discs it appeared on).

The `.gltf` references its textures as the PNG files beside it rather than containing them,
since The Models Resource rejects glTF/FBX submissions with textures inside the file; keep
the `.bin` and PNGs with it.

It also rips the 3D **battle backgrounds** (static scenery, one folder per scene, listed in
`battle_scenes.tsv`), and the 3D **world map** terrain with its textures; see
"Battle backgrounds" and "World map" below.

No GUI and no Blender needed (except for `.blend` files): plain Python 3.9+ with `numpy` and
`Pillow`.

## Install

```
pip install numpy pillow
```

## Usage

```
# all four discs at once (duplicates are merged, animations are pooled across discs)
python ff9rip.py "FF9 (Disc 1).cue" "FF9 (Disc 2).cue" "FF9 (Disc 3).cue" "FF9 (Disc 4).cue" -o ff9_models

# ECM-compressed images work too: pass the .bin.ecm, or the .cue (its .bin may exist only as .bin.ecm)
python ff9rip.py "FF9 (Disc 1).bin.ecm" "FF9 (Disc 2).bin.ecm" "FF9 (Disc 3).bin.ecm" "FF9 (Disc 4).bin.ecm" -o ff9_models

# or an FF9.IMG pulled out of a disc with 7-Zip
python ff9rip.py FF9.IMG -o ff9_models

# only some categories / models
python ff9rip.py FF9.IMG -o out --dirs world-map            # just the world map
python ff9rip.py FF9.IMG -o out --dirs battle-scenes        # just the battle backgrounds
python ff9rip.py FF9.IMG -o out --dirs party,enemies        # just party + enemy models
python ff9rip.py FF9.IMG -o out --dirs summons              # just the summons
python ff9rip.py FF9.IMG -o out --only 152,285              # Goblin + Battle Zidane
```

Inputs can be `.cue`, raw `.bin` (2352-byte sectors), `.iso`, `.bin.ecm`, or `FF9.IMG` itself.
`.ecm` images are decoded to a temporary `.bin`, which needs about 700 MB of free space per disc
and is deleted as soon as FF9.IMG has been extracted. That takes ~30 s per disc. The checksum
stored in the `.ecm` is verified, so a corrupt or truncated download is reported instead of
producing broken models.
`.chd` / `.pbp` images must be converted to `.bin/.cue` first (e.g. `chdman extractcd`).

Options:

| option | effect |
|---|---|
| `--list` | list what would be ripped (folder and file, internal name), write nothing and stop |
| `--dump files` | instead of ripping, copy every file of each disc image (FF9.IMG included) to `<out>/_dump/files/discN/` |
| `--formats LIST` | what to write for each model, comma-separated: `gltf` (`.gltf` + `.bin`), `glb`, `dae`, `obj`, `blend` (made by Blender from the glTF, see `--blender`); `none` for the textures only. Default: `gltf` (`--format` is the same option) |
| `--fps N` | play every clip at N frames per second (default: per clip, the game's rate, see "Animation timing") |
| `--no-bones` | no skeletons: the meshes are written frozen in their bind pose (see `--rest-pose`), without joints or animations |
| `--no-anims` | no animations (the models rest in their raw rest pose, as with `--rest-pose`); the texture animations stay |
| `--blender PATH` | the Blender program that makes the `.blend` files of `--formats blend` (default: `$BLENDER`, `blender` on the PATH, or the usual install folders) |
| `--tmp DIR` | folder for temporary files (FF9.IMG copied out of each disc image, decoded `.ecm` images: ~700 MB per disc; default: the system's temporary folder) |
| `-v`, `--verbose` | print more: what is being done, details, and a traceback for each model that fails |
| `--layout FILE` | output layout file (default `output_layout.tsv`; `none` = automatic folders by directory) |
| `--dirs LIST` | what to rip, by name or FF9.IMG directory number: `world-models` (3), `field` (4), `battle-scenes` (6), `enemies` (7), `weapons` (8), `party` (10), `world-map` (12), `summons` (13). Default: everything |
| `--only ID,ID,...` | only these model IDs (see `model_names.tsv`); battle scenes and the world map are skipped when it's given |
| `--rest-pose` | use the raw rest pose instead of the idle pose (see below) |

Disc 1 takes about a minute and produces 446 models (~490 MB, mostly DAE).

## Output layout

```
ff9_models/
  manifest.tsv  battle_scenes.tsv  world_map.tsv  summons.tsv
  PARTY_BATTLE/Zidane/0285_Battle_ZidaneA.{gltf,bin} + _tex00.png, _tex01.png
  PARTY_BATTLE/Zidane/5414_Battle_ZidaneB...
  PARTY_FIELD/Zidane/0098_Zidane...
  BOSS/Antlion/0350_Enemy_Antlion...  + 0442_Antlion... (its field version)
  ENEMY/Goblin/0152_Enemy_Goblin...
  NPC/Human_Man/0101_ManC...  0111_ManA...  0183_ManB...
  OBJECT/Chest/0075_ChestA...
  WEAPON/Hammer/0037_Weapon_Hammer...
  WORLD/WorldMap/1021_World_Map.* + 1021_World_Map_alternate_blocks.*
  SUMMON/Carbuncle/177_Carbuncle-Ruby...  493_Carbuncle-Pearl...
  BG_BATTLE/Alexandria_Castle_Queen_s_Chamber/007_Alexandria_Castle_Queen_s_Chamber...
  UNUSED/Enemy_DummyA/0007_Enemy_DummyA...
```

Where everything goes is set by `output_layout.tsv`: one row per exported item, with its
kind (`model`, `scene` for battle backgrounds, `spell` for summons and other spell models,
`worldmap`), its game ID, the folder (any path under the output directory) and the file
name. Models that are texture swaps of each other, or the same character with other
animations (an enemy and its field version), share a folder. The layout was sorted by
hand for all four discs. To change it, edit the file; `--layout other.tsv` uses another
file, and `--layout none` the automatic layout (folders by archive directory: `FIELD`,
`WORLD`, `ENEMY`…). Anything the file doesn't list goes where the automatic layout puts it
(on disc 1 that is only `WORLD/World_Chocobo_Garden`).

File names start with the game's own ID (the model number Hades Workshop and Memoria use,
the battle background or spell animation number), which keeps them unique and traceable;
the rest is the model's name, which the layout file can change (e.g. `0255_Fabryce`, the
French name, is written as `0255_Catoblepas`). Textures, `.obj`/`.dae` and texture-animation
frames take the same name. If the same model turns up with genuinely different geometry or
textures, the extra versions get `_v2`, `_v3`… on the file name.

A model stored in several archive directories (Marcus, Baku, Blank and Cinna are in both
the world and the field directories) is exported once, with the clips of all its copies.

Units: 1 FF9 unit = 1/256 m, so Zidane is ~1.7 m tall. GLB/OBJ/DAE are Y-up. In the GLB and
DAE the Z-up to Y-up turn is part of the root bones, not of a parent node, so in Blender the
armature object imports unrotated and every clip starts exactly at the rest pose. To move or
rotate a model in Blender, transform the armature (the mesh's parent). Moving the mesh
object on its own works only while the bones are at rest (frame 0): in any other pose
Blender re-deforms the moved mesh with the posed bones.

## Why the "idle pose" and not a T-pose

The PS1 data has no bind pose. Each vertex is stored relative to the bone it's attached to,
and a skeleton only stores bone lengths and parents, not rest rotations. A model only gets
assembled when an animation supplies rotations. With every rotation at zero, all bones point
the same way and the body parts are piled into a line. So the bind pose is taken from the first
frame of the model's idle animation (`IDLE`, or clip `_000` for battle models). The manifest
column `bind_pose` says which. `--rest-pose` gives you the raw version if you want it.

Models without an idle clip use a standing clip or a one-frame `_B`/`_P` clip (Hades
Workshop labels these "Dummy"), which is usually a good neutral pose for props. A few
dummy clips were authored for an older bone order of their model, though: posed with
them, the field airships' propellers and ailerons get each other's rotations and scatter.
So a dummy clip is skipped as the bind pose when most of its bone rotations occur in one
of the model's real clips, but on different bones. On disc 1 this affects exactly the
three field airships, which use their FLY clip instead. The dummy clips are still
exported.

## Shading

The PS1 draws these models without lighting: the texture colour is what you see. Every
polygon's colour value is the neutral 128,128,128 (which leaves the texture unchanged), and
field scenes tint models at runtime, not through model data. So the GLB materials use
`KHR_materials_unlit` (supported by Blender, three.js, Babylon, Godot and others), and the OBJ
materials use `illum 0` (colour only, no lighting). The DAE keeps a plain Lambert material with
the texture as diffuse: COLLADA's unlit `<constant>` shader comes into Blender 4.x as a black
material, so it would do more harm than good.

## Animation timing

The game advances one animation frame per logic tick, and the PS1 logic runs at 15 ticks/s in
battle, 30 on the field and 20 on the world map. Each clip gets the rate of the engine that
plays it, read from its name (`ANH_..._B0_...` battle, `_F0_` field, `_W0_` world map). So the
field versions of party members, which are stored alongside the battle models, still play at
30 fps. Every frame lasts one tick, so a clip of N frames lasts N/fps seconds (the last frame
is held for one tick) and loops cycle at in-game speed. Each GLB animation records its `fps`
and `frames` in its `extras`. Field scripts can change some actors' speeds; that's per-scene
behaviour and isn't part of the model data.

## Animation names and order

The PS1 data only has numeric animation IDs. The names come from the Steam port's asset names
(via Memoria's database), which is how Square labelled them. Field and world-map clips have
descriptive names (`ANH_SUB_F0_BTX_WALK`); battle clips are numbered (`ANH_MON_B3_125_000`).

Numbered clips get what the number means appended:

- Party battle models: the number is a fixed motion slot, e.g. `ANH_MAIN_B0_001_103_ATTACK`
  or `ANH_MAIN_B0_001_501_WIN_LOOP` (slot table from Memoria's
  `BattlePlayerCharacter.PlayerMotionNum`). Freya's Jump clips are `_110_JUMP_START`,
  `_111_JUMP_AIRBORNE` and `_112_JUMP_ATTACK`. Other party special moves keep their numbers.
- Enemies and everything else: the hand-made label from Hades Workshop's animation
  database, e.g. `ANH_MON_B3_001_000_Idle`, `ANH_MON_B3_001_007_Hit_Alternate`,
  `ANH_MON_B3_001_030_Goblin_Punch_1`. Multi-part attacks are numbered in play order
  (`Goblin_Punch_1` … `_5`). The labels are in `animation_labels.tsv`; to refresh them from
  a newer Hades Workshop, run `tools/extract_hw_animation_labels.py
  path/to/hades-workshop/Source/Database_Animation.cpp`.

Clips are ordered with the bind-pose (idle) clip first and the rest alphabetically. Importers
such as Blender make the first clip the active action, so the model opens in its idle.

## How animations are matched to models

Animation names (from Memoria) encode their owner: `ANH_MON_B3_001_*` belongs to
`GEO_MON_B3_001` (Goblin). Matching, in order (`anim_match` column):

1. **exact**: named for this model.
2. **variant**: named for a sibling variant of the same character, with the same bones
   (e.g. `GEO_NPC_F1_BBA` Grandma uses the `ANH_NPC_F0_BBA_*` clips). The same bone count
   isn't enough: the moogle child (`GEO_NPC_F2_MOG`) has as many bones as the adult
   moogles but arranged differently, so its clips scrambled them. A sibling's clips are
   only used if its model has the same bone hierarchy (each bone's parent); bone lengths
   may differ.
3. **skeleton**: stored next to the model and authored for an identical skeleton. This is how
   Trance forms get their base form's 34 battle animations.

Weapons have no animations in the game data.

## Battle backgrounds

The 151 battle backgrounds on disc 1 (all of the game's, including late-game ones) are static
meshes: each scene is split into several objects (sky dome, ground, walls, props), which stay
separate nodes/objects in every format. Same units as the characters (1/256 m), so models can be
dropped straight in. Names and codes (`B065`...) come from Hades Workshop's scene list.

- **Baked shading as vertex colours.** Each face carries a colour that tints its texture (that's
  how the scenery gets its shadows). It's exported as vertex colours, multiplied with the texture
  by the unlit GLB material. Blender's GLB importer wires this up automatically; its DAE and OBJ
  importers import the colours as a colour attribute but don't connect them to the material.
- **Semi-transparent faces** (water, glows) get separate blended materials. GLB only has alpha
  blending, so the PS1's additive/subtractive modes are approximated; the material name keeps
  the original mode (`tex03_add`, `tex05_half`...).
- Textures are cut from a virtual PS1 VRAM the way the GPU reads them (texture page + palette),
  and cropped to the area the faces use.
- Not exported: animated scenery parts and texture animations (scrolling water, flickering
  lights). These live in two other entry types (`0x19`, `0x1a`) that haven't been decoded yet.

## World map

The world map terrain is its own format, which isn't documented elsewhere; it was
reverse-engineered for this tool (format notes at the top of `worldmap.py`). The result is
one model of the whole world: 274 terrain blocks on a 24×20 grid, 162,825 triangles, at the
same scale as everything else (1/256 m, so the world is about 1.5 × 1.3 km), centred on the
origin, Y up.

- **Objects per block**: each grid cell is an object (`Block_<x>_<y>`), with its water
  (`..._water`) and landmarks (`..._landmarks`: towns, castles, caves, the Iifa Tree...) as
  separate objects, so they can be hidden or animated on their own.
- **Alternate blocks**: 25 cells have a second version that the game swaps in at some point in
  the story (landmarks appearing or disappearing). They're in a separate model,
  `..._alternate_blocks`, in the same coordinates, so each one sits exactly over the block it
  replaces.
- **Textures** come from a library of 154 textures (directory 1) that the game keeps loaded in
  VRAM everywhere on the world map. This was confirmed against VRAM dumps taken in six
  different regions of the PAL version. Water, lava and waterfall textures, and some palette
  entries, are animated at runtime; the exported textures are their stored first frame.
- **Landmark textures** come from 21 texture packs stored in the world map file, which the
  game streams into VRAM for whichever landmark is nearby. Each block names its landmark set,
  and the tool works out which pack belongs to which set from the data (see `worldmap.py`);
  this was checked against the VRAM dumps. Five landmarks have a before/after pair of
  textures for a story event (a lava field cooling, damage to Alexandria Castle and another
  building, a cave opening, and one subtler change). The main model uses the "before" textures; the alternate blocks
  use the "after" ones. Materials are named `landmarkNN_<palette>`.
- Directory 12's second file (1031) holds exactly the same blocks indexed differently and isn't
  exported separately. Two extra blocks at the start of the file, which the grid doesn't
  reference, are also skipped.

## Summons

The summons (eidolons) aren't stored with the other models: each is part of its spell
animation, the self-contained effect file the battle engine plays when it's cast (FF9.IMG
directory 13, 511 files numbered as in Hades Workshop). A spell file holds the effect's
code, sounds and effect textures, and for summons the creature itself. Its model is in the
same format as the battle models, followed by its animations, with five or six 128×128
8-bit textures in a separate entry. Format notes are in `summon.py`.

Every battle summon is on disc 1. Alexander isn't a battle summon, so there's no spell model for him:

```
SUMMON/Shiva  Ifrit  Ramuh  Atomos  Odin  Leviathan  Bahamut  Ark  Ark-Short  Fenrir  Phoenix
       Madeen  Carbuncle-Ruby  Carbuncle-Pearl  Carbuncle-Emerald  Carbuncle-Diamond
SPELL/Death   (the figure the enemies' Death spells and Grand Cross show)
```

The folder prefix is the spell animation number. Files that show the same model with the
same textures are merged, with all their clips: Fenrir's two forms (`Fenrir_Earth_00`…,
`Fenrir_Wind_00`…) and Phoenix with Rebirth Flame. The four Carbuncles and Ark's short
version recolour their textures, so they are separate models. Clips are named after the
spell and numbered in storage order. They play at the battle rate, 15 fps: the effect
engine advances once per battle tick (Memoria calls `SFX_Update` from the battle loop).
Most summons have one Full and one Short spell. Only Ark's Short spell has its own model;
the others reuse the Full one.

The bind pose is the first clip's first frame, unless that frame is less than half as tall
as another clip's. Bahamut's first clips start mid-dive, so he uses `Bahamut_03`, and Phoenix uses
`Phoenix_01`. The effects themselves (flames, ice, lightning, the camera moves) are
programs with their own data and aren't exported.

## Texture animations

Eyes blinking, mouths moving, glowing lights and colour cycles are done on the PS1 by
copying small rectangles of texture over the model's texture in VRAM (FF9.IMG entry type
0x19; format notes in `texanim.py`). For every model that has them (178 on disc 1, 363
distinct frames), each frame of each animation is written as a complete copy of the
affected texture with that frame pasted in, cropped like the base texture:

```
PARTY_BATTLE/ZidaneA/0285_Battle_ZidaneA_tex00.png               default (eyes open)
PARTY_BATTLE/ZidaneA/0285_Battle_ZidaneA_tex00_anim0_frame00.png eyes closed
PARTY_BATTLE/ZidaneA/0285_Battle_ZidaneA_tex00_anim1_frame00.png eyes open (7 texels differ from the default)
```

So each PNG is a drop-in replacement for `<name>_texNN.png`. A frame identical to the
default texture or to a frame already written is skipped, so numbering can have gaps:
most characters have three animations (close the eyes, open them, and a two-frame blink
the game plays at random intervals), and the blink's frames are the same as the first
two, so it writes nothing. Further animations are mouth movements, lights and the like.
The manifest columns `texture_anims` and `texture_frames` count the animations and the
PNGs written. Battle backgrounds and the world map have texture animations of their own
(scrolling water, flickering lights); those aren't exported.

## Known limitations

- Texture animations are exported as one PNG per frame, not as animations inside the
  GLB/DAE (neither format has a standard way to swap texture regions). The model files use
  the default texture.
- Semi-transparency blend modes aren't carried over. Black texels without the PSX
  transparency bit become alpha-cutout.
- "Untextured" polygon types (gouraud/flat) get a grey material. None occur on disc 1.
- Spell effects (directory 13) aren't ripped.
- **Blender 5.0+ has no COLLADA importer**: use the GLB there, Blender ≤ 4.5, or a DAE add-on.

## Files

| file | purpose |
|---|---|
| `ff9rip.py` | command-line driver |
| `ff9img.py` | FF9.IMG archive, model, TIM texture and animation parser |
| `exporters.py` | skinned models as the riplib model (`riplib/model.py`), which `riplib/export.py` writes as GLB, DAE, OBJ/MTL and PNG |
| `battlescene.py` | battle background parser |
| `worldmap.py` | world map terrain parser + texture library (format notes inside) |
| `vram.py` | virtual PS1 VRAM: texture pages + palettes, as the GPU reads them |
| `static_export.py` | static scenery as the riplib model (vertex colours, blend modes) |
| `riplib/` | code shared by every *rip script (FF8rip, FF9rip, FFTrip, CvSotNrip, MGSrip, MPHDSrip, SotCrip, SC2rip; the same files in each): `discimage.py` + `ecm.py` read disc images (`.cue`/`.bin`/`.iso`/`.bin.ecm`), `ndsrom.py` DS ROMs; `model.py` is the model every ripper builds before writing files (nodes, meshes, skins, materials, animations), which `export.py` writes as glTF, GLB, COLLADA and OBJ |
| `model_names.tsv` | 710 model IDs → internal code + readable name |
| `animation_names.tsv` | 14,111 animation IDs → internal names |
| `battle_scene_names.tsv` | 178 battle scene IDs → code + readable name |
| `output_layout.tsv` | output folder and file name of every model, battle background, summon and the world map |
| `summon.py` | summon / spell models: directory 13 file table, spell file chunks, model + textures + animations |
| `spell_animation_names.tsv` | spell animation numbers → names (Hades Workshop) |
| `animation_labels.tsv` | animation name → Hades Workshop label, appended to numbered clips |
| `tools/extract_hw_animation_labels.py` | regenerates `animation_labels.tsv` from Hades Workshop's source |
| `tools/render_glb.py` | optional: software-render a GLB (any clip/frame) to a PNG preview |

## Decoding an .ecm on its own

`riplib/ecm.py` is a full ECM decoder (rebuilds sector EDC/ECC). If you want the plain `.bin` for an emulator:

```
python -c "from riplib import ecm; ecm.decode('Disc 1.bin.ecm', 'Disc 1.bin')"
```

## Verification done

On disc 1: 446/446 GLBs pass the Khronos glTF Validator with 0 errors and 0 warnings. 446/446
DAEs parse with pycollada. GLB, DAE and OBJ were imported into Blender 4.2 and give the same
geometry for the same clip/frame. Orientation was checked against Beatrix's eyepatch (right
eye), so models are not mirrored. The ECM decoder was tested against a line-by-line port of
the reference `ecm.c`: Mode 1 and Mode 2 Form 1/2 sectors, literals, corrupt checksums and
truncated files. A full-size disc image round-trips byte-exact. Battle backgrounds (151) and
the world map pass the glTF validator too, and the world map imports into Blender 4.2 with
all 561 objects and its unlit textured materials.

## Credits

- ECM format: Neill Corlett's ECM tools (as maintained in alucryd's ecm-tools).
- Format research: the Qhimm.com community; arcanis' trivia.ff9 wiki;
  Chev's [FF9_Blender_Importer](https://github.com/Chevluh/FF9_Blender_Importer), whose
  coordinate conventions this tool reproduces.
- Battle background format and scene names: Hades Workshop.
- World map format: reverse-engineered for this tool, with VRAM dumps from DuckStation to
  confirm how the textures are laid out at runtime.
- Model names, enemy animation labels, spell animation names: [Hades Workshop](https://github.com/Tirlititi/hades-workshop)
  by Tirlititi (GPLv3).
- Animation names and frame rates: [Memoria](https://github.com/Albeoris/Memoria) by Albeoris.

## License

FF9rip is free software, released under the GNU General Public License version 3 (see
`LICENSE`). It includes data derived from Hades Workshop (`model_names.tsv`,
`animation_labels.tsv`, `battle_scene_names.tsv`, `spell_animation_names.tsv`), which is
GPLv3 as well.

The ripped models and textures are Square Enix's; this license covers the tool only.
