"""
Static (unskinned) models such as battle backgrounds and the world map, as a
riplib.model.Model (to_model): one node per object, unlit materials, vertex colours. riplib.export
writes it as GLB, OBJ/MTL (vertex colours as 'v x y z r g b'), COLLADA, and PNG textures.

Semi-transparent faces get blended materials. glTF can only alpha-blend, so the PS1's
blend modes are approximated: half (0.5 back + 0.5 front) -> alpha 0.5; add / sub
(back +/- front) -> alpha 0.5; quarter (back + 0.25 front) -> alpha 0.25. The material
name keeps the original mode (e.g. tex03_add) so it can be fixed up by hand.
"""
from riplib import model as rm

BLEND_ALPHA = {"half": 0.5, "add": 0.5, "sub": 0.5, "quarter": 0.25}


def _tex_file(model, mat):
    return f"{model.name}_{mat['name'].split('_')[0]}.png"


def to_model(model, extras=None):
    """The riplib.model.Model of a StaticModel."""
    out = rm.Model(model.name, source="Final Fantasy IX (PS1)", generator="ff9rip", extras=extras)
    keys = sorted(model.materials, key=lambda k: model.materials[k]["name"])
    images, mats = {}, {}
    for k in keys:
        m = model.materials[k]
        tex = None
        if m["texture"] is not None:
            if m["slot"] not in images:
                images[m["slot"]] = rm.Image(_tex_file(model, m)[:-4], m["texture"])
            tex = rm.Texture(images[m["slot"]], wrap="clamp", filter="nearest")
        if m["blend"]:
            mode, alpha = "BLEND", BLEND_ALPHA[m["blend"]]
        else:
            mode, alpha = ("MASK" if tex is not None else "OPAQUE"), 1.0
        rgb = (1.0, 1.0, 1.0) if tex is not None else (0.5, 0.5, 0.5)
        mats[k] = rm.Material(m["name"], tex, color=rgb + (alpha,), alpha_mode=mode, blend=m["blend"])
    used = {p["material"] for _o, prims in model.objects for p in prims}
    for k in keys:
        if k in used:
            out.add_material(mats[k])
    for oname, prims in model.objects:
        if not prims:
            continue
        rp = [rm.Primitive(mats[p["material"]], p["pos"], p["tris"], nrm=p["nrm"], col=p["col"],
                           uv=p["uv"] if model.materials[p["material"]]["texture"] is not None else None)
              for p in prims]
        out.add_mesh(rm.Mesh(oname, rp))
    return out
