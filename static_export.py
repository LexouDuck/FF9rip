"""
Exporters for static (unskinned) models such as battle backgrounds and the world map:
GLB (one node per object, unlit materials, vertex colours), OBJ/MTL (vertex colours as
'v x y z r g b'), COLLADA, and PNG textures.

Semi-transparent faces get blended materials. glTF can only alpha-blend, so the PS1's
blend modes are approximated: half (0.5 back + 0.5 front) -> alpha 0.5; add / sub
(back +/- front) -> alpha 0.5; quarter (back + 0.25 front) -> alpha 0.25. The material
name keeps the original mode (e.g. tex03_add) so it can be fixed up by hand.
"""
import json
import os
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

from exporters import UNLIT, _Buf, png_bytes

BLEND_ALPHA = {"half": 0.5, "add": 0.5, "sub": 0.5, "quarter": 0.25}


def _tex_file(model, mat):
    return f"{model.name}_{mat['name'].split('_')[0]}.png"


def write_textures(folder, model):
    done = set()
    for mat in model.materials.values():
        if mat["texture"] is None:
            continue
        fn = _tex_file(model, mat)
        if fn not in done:
            Image.fromarray(mat["texture"], "RGBA").save(os.path.join(folder, fn), optimize=True)
            done.add(fn)


def write_glb(path, model, extras=None, embed_textures=False):
    """Static GLB; textures are referenced as the PNG files write_textures writes next to it,
    unless embed_textures."""
    buf = _Buf()
    keys = sorted(model.materials, key=lambda k: model.materials[k]["name"])
    mat_index, materials, images, textures, img_of_slot = {}, [], [], [], {}
    for k in keys:
        m = model.materials[k]
        mat = dict(name=m["name"], extensions={UNLIT: {}},
                   pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0))
        if m["texture"] is not None:
            if m["slot"] not in img_of_slot:
                if embed_textures:
                    images.append(dict(name=_tex_file(model, m)[:-4], mimeType="image/png",
                                       bufferView=buf.view(png_bytes(m["texture"]))))
                else:
                    images.append(dict(name=_tex_file(model, m)[:-4], uri=_tex_file(model, m)))
                textures.append(dict(sampler=0, source=len(images) - 1))
                img_of_slot[m["slot"]] = len(textures) - 1
            mat["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=img_of_slot[m["slot"]])
        else:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [0.5, 0.5, 0.5, 1.0]
        if m["blend"]:
            mat["alphaMode"] = "BLEND"
            f = mat["pbrMetallicRoughness"].setdefault("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
            f[3] = BLEND_ALPHA[m["blend"]]
        elif m["texture"] is not None:
            mat.update(alphaMode="MASK", alphaCutoff=0.5)
        materials.append(mat)
        mat_index[k] = len(materials) - 1

    nodes = [dict(name=model.name, children=[])]
    meshes = []
    for oname, prims in model.objects:
        if not prims:
            continue
        gprims = []
        for p in prims:
            attrs = dict(POSITION=buf.accessor(p["pos"], 5126, "VEC3", 34962, True),
                         NORMAL=buf.accessor(p["nrm"], 5126, "VEC3", 34962))
            if not np.all(p["col"] == 1.0):   # omit all-white vertex colours
                attrs["COLOR_0"] = buf.accessor(p["col"], 5126, "VEC4", 34962)
            if model.materials[p["material"]]["texture"] is not None:
                attrs["TEXCOORD_0"] = buf.accessor(p["uv"], 5126, "VEC2", 34962)
            gprims.append(dict(attributes=attrs, material=mat_index[p["material"]],
                               indices=buf.accessor(p["tris"].reshape(-1), 5125, "SCALAR", 34963)))
        meshes.append(dict(name=oname, primitives=gprims))
        nodes.append(dict(name=oname, mesh=len(meshes) - 1))
        nodes[0]["children"].append(len(nodes) - 1)
    gltf = dict(asset=dict(version="2.0", generator="ff9rip"), scene=0,
                scenes=[dict(name=model.name, nodes=[0])], nodes=nodes, meshes=meshes,
                materials=materials, bufferViews=buf.views, accessors=buf.accessors,
                buffers=[dict(byteLength=0)], extensionsUsed=[UNLIT])
    if images:
        gltf.update(images=images, textures=textures,
                    samplers=[dict(magFilter=9728, minFilter=9728, wrapS=33071, wrapT=33071)])
    if extras:
        gltf["asset"]["extras"] = extras
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf["buffers"][0]["byteLength"] = len(buf.data)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf.data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(buf.data), 0x004E4942))
        f.write(buf.data)


def write_obj(folder, model):
    name = model.name
    L = [f"# {name} - ripped from Final Fantasy IX (PS1) with ff9rip",
         "# vertex colours: v x y z r g b (they tint the texture, as on the PS1)",
         f"mtllib {name}.mtl"]
    base = 1
    for oname, prims in model.objects:
        if not prims:
            continue
        L.append(f"o {oname}")
        for p in prims:
            for q, c in zip(p["pos"], p["col"]):
                L.append(f"v {q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
            for uv in p["uv"]:
                L.append(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}")
            for n in p["nrm"]:
                L.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
            L.append(f"usemtl {model.materials[p['material']]['name']}")
            for t in p["tris"]:
                a, b, c = (int(i) + base for i in t)
                L.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            base += len(p["pos"])
    M = [f"# {name}"]
    for k in sorted(model.materials, key=lambda k: model.materials[k]["name"]):
        m = model.materials[k]
        M += ["", f"newmtl {m['name']}", "Ka 1.000 1.000 1.000",
              "Kd 1.000 1.000 1.000" if m["texture"] is not None else "Kd 0.500 0.500 0.500",
              "Ks 0.000 0.000 0.000", f"d {BLEND_ALPHA.get(m['blend'], 1.0)}", "illum 0"]
        if m["texture"] is not None:
            M.append(f"map_Kd {_tex_file(model, m)}")
    with open(os.path.join(folder, f"{name}.obj"), "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(folder, f"{name}.mtl"), "w", newline="\n") as f:
        f.write("\n".join(M) + "\n")


def _fl(a):
    return " ".join(f"{float(x):.6g}" for x in np.asarray(a).reshape(-1))


def write_dae(path, model):
    name = model.name
    keys = sorted(model.materials, key=lambda k: model.materials[k]["name"])
    mid = {k: f"{name}_{model.materials[k]['name']}" for k in keys}
    X = ['<?xml version="1.0" encoding="utf-8"?>',
         '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
         '<asset><contributor><authoring_tool>ff9rip</authoring_tool></contributor>'
         '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
         '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>', "<library_images>"]
    imgs = {}
    for k in keys:
        m = model.materials[k]
        if m["texture"] is not None and m["slot"] not in imgs:
            imgs[m["slot"]] = f"{name}_img_{m['name'].split('_')[0]}"
            X.append(f'<image id="{imgs[m["slot"]]}"><init_from>{escape(_tex_file(model, m))}</init_from></image>')
    X.append("</library_images><library_effects>")
    for k in keys:
        m = model.materials[k]
        X.append(f'<effect id="{mid[k]}_fx"><profile_COMMON>')
        if m["texture"] is not None:
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{imgs[m["slot"]]}</init_from></surface></newparam>'
                     '<newparam sid="samp"><sampler2D><source>surf</source><minfilter>NEAREST</minfilter>'
                     '<magfilter>NEAREST</magfilter></sampler2D></newparam>')
            diffuse = '<texture texture="samp" texcoord="UVMap"/>'
        else:
            diffuse = "<color>0.5 0.5 0.5 1</color>"
        tr = (f"<transparency><float>{BLEND_ALPHA[m['blend']]}</float></transparency>" if m["blend"] else "")
        X.append(f'<technique sid="common"><lambert><diffuse>{diffuse}</diffuse>{tr}</lambert></technique>'
                 "</profile_COMMON></effect>")
    X.append("</library_effects><library_materials>")
    for k in keys:
        X.append(f'<material id="{mid[k]}" name="{model.materials[k]["name"]}"><instance_effect url="#{mid[k]}_fx"/></material>')
    X.append("</library_materials><library_geometries>")
    nodes = []
    for oname, prims in model.objects:
        if not prims:
            continue
        gid = f"{name}_{oname}"
        pos = np.vstack([p["pos"] for p in prims])
        nrm = np.vstack([p["nrm"] for p in prims])
        col = np.vstack([p["col"] for p in prims])[:, :3]
        uv = np.vstack([p["uv"] for p in prims]).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        X.append(f'<geometry id="{gid}" name="{oname}"><mesh>')
        for sid, arr, params in (("pos", pos, "XYZ"), ("nrm", nrm, "XYZ"), ("uv", uv, "ST"), ("col", col, "RGB")):
            X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_fl(arr)}</float_array>'
                     f'<technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" stride="{len(params)}">'
                     + "".join(f'<param name="{c}" type="float"/>' for c in params) + "</accessor></technique_common></source>")
        X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
        base = 0
        for p in prims:
            X.append(f'<triangles material="{model.materials[p["material"]]["name"]}" count="{len(p["tris"])}">'
                     f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
                     f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>'
                     f'<input semantic="TEXCOORD" source="#{gid}_uv" offset="0" set="0"/>'
                     f'<input semantic="COLOR" source="#{gid}_col" offset="0" set="0"/>'
                     f'<p>{" ".join(str(int(i) + base) for i in p["tris"].reshape(-1))}</p></triangles>')
            base += len(p["pos"])
        X.append("</mesh></geometry>")
        used = sorted({p["material"] for p in prims}, key=lambda k: model.materials[k]["name"])
        nodes.append(f'<node id="{gid}_node" name="{oname}" type="NODE"><instance_geometry url="#{gid}">'
                     "<bind_material><technique_common>"
                     + "".join(f'<instance_material symbol="{model.materials[k]["name"]}" target="#{mid[k]}">'
                               '<bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>'
                               "</instance_material>" for k in used)
                     + "</technique_common></bind_material></instance_geometry></node>")
    X.append("</library_geometries>")
    X.append(f'<library_visual_scenes><visual_scene id="{name}_scene" name="{name}">'
             f'<node id="{name}_root" name="{name}" type="NODE">' + "".join(nodes) + "</node>"
             f'</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#{name}_scene"/></scene>')
    X.append("</COLLADA>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
