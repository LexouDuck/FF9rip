"""
COLLADA 1.4.1 (.dae) writer: skinned mesh in the bind pose, joint hierarchy, and all
animations laid out one after another on a single timeline, each also described by an
<animation_clip> (start/end times) for importers that support clips.
"""
import numpy as np
from xml.sax.saxutils import escape

import exporters


def _f(arr, fmt="{:.6g}"):
    return " ".join(fmt.format(float(x)) for x in np.asarray(arr).reshape(-1))


def _mat(m):
    return _f(np.asarray(m).reshape(4, 4))  # COLLADA matrices are row-major


def write_dae(path, name, mesh, prims, pose, bind_mats, anims):
    nb = len(mesh.bones)
    jid = [f"{name}_bone_{b:02d}" for b in range(nb)]
    jsid = [f"bone_{b:02d}" for b in range(nb)]
    X = []
    X.append('<?xml version="1.0" encoding="utf-8"?>')
    X.append('<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">')
    X.append('<asset><contributor><authoring_tool>ff9rip</authoring_tool></contributor>'
             '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
             '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>')

    # ---- images / effects / materials
    mats_used = []
    for p in prims:
        if p["material"] not in mats_used:
            mats_used.append(p["material"])
    X.append("<library_images>")
    for m in mats_used:
        if m >= 0:
            X.append(f'<image id="{name}_img{m:02d}" name="{name}_tex{m:02d}">'
                     f'<init_from>{escape(name)}_tex{m:02d}.png</init_from></image>')
    X.append("</library_images>")
    X.append("<library_effects>")
    for m in mats_used:
        mid = f"mat{m:02d}" if m >= 0 else "untextured"
        X.append(f'<effect id="{name}_{mid}_fx"><profile_COMMON>')
        if m >= 0:
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{name}_img{m:02d}</init_from>'
                     f'</surface></newparam>'
                     f'<newparam sid="samp"><sampler2D><source>surf</source>'
                     f'<minfilter>NEAREST</minfilter><magfilter>NEAREST</magfilter></sampler2D></newparam>')
            diffuse = '<texture texture="samp" texcoord="UVMap"/>'
        else:
            diffuse = '<color>0.5 0.5 0.5 1</color>'
        X.append(f'<technique sid="common"><lambert><diffuse>{diffuse}</diffuse></lambert></technique>'
                 f'</profile_COMMON></effect>')
    X.append("</library_effects>")
    X.append("<library_materials>")
    for m in mats_used:
        mid = f"mat{m:02d}" if m >= 0 else "untextured"
        X.append(f'<material id="{name}_{mid}" name="{mid}"><instance_effect url="#{name}_{mid}_fx"/></material>')
    X.append("</library_materials>")

    # ---- geometry: one vertex array, one <triangles> per material
    pos = np.vstack([p["pos"] for p in prims])
    nrm = np.vstack([p["nrm"] for p in prims])
    uv = np.vstack([p["uv"] for p in prims]).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    joints = np.concatenate([p["joint"] for p in prims])
    nv = len(pos)
    gid = f"{name}_geom"
    X.append(f'<library_geometries><geometry id="{gid}" name="{name}"><mesh>')
    for sid, arr, params in (("pos", pos, "XYZ"), ("nrm", nrm, "XYZ"), ("uv", uv, "ST")):
        k = len(params)
        X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_f(arr)}</float_array>'
                 f'<technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" stride="{k}">'
                 + "".join(f'<param name="{c}" type="float"/>' for c in params)
                 + "</accessor></technique_common></source>")
    X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
    base = 0
    for p in prims:
        mid = f"mat{p['material']:02d}" if p["material"] >= 0 else "untextured"
        X.append(f'<triangles material="{mid}" count="{len(p["tris"])}">'
                 f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
                 f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>'
                 f'<input semantic="TEXCOORD" source="#{gid}_uv" offset="0" set="0"/>'
                 f'<p>{" ".join(str(int(i) + base) for i in p["tris"].reshape(-1))}</p></triangles>')
        base += len(p["pos"])
    X.append("</mesh></geometry></library_geometries>")

    # ---- skin controller
    cid = f"{name}_skin"
    ibm = np.array([np.linalg.inv(m) for m in bind_mats])
    X.append(f'<library_controllers><controller id="{cid}"><skin source="#{gid}">'
             f'<bind_shape_matrix>{_mat(np.eye(4))}</bind_shape_matrix>'
             f'<source id="{cid}_j"><Name_array id="{cid}_j_a" count="{nb}">{" ".join(jsid)}</Name_array>'
             f'<technique_common><accessor source="#{cid}_j_a" count="{nb}" stride="1">'
             f'<param name="JOINT" type="name"/></accessor></technique_common></source>'
             f'<source id="{cid}_ibm"><float_array id="{cid}_ibm_a" count="{16 * nb}">'
             + " ".join(_mat(m) for m in ibm) +
             f'</float_array><technique_common><accessor source="#{cid}_ibm_a" count="{nb}" stride="16">'
             f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
             f'<source id="{cid}_w"><float_array id="{cid}_w_a" count="1">1</float_array>'
             f'<technique_common><accessor source="#{cid}_w_a" count="1" stride="1">'
             f'<param name="WEIGHT" type="float"/></accessor></technique_common></source>'
             f'<joints><input semantic="JOINT" source="#{cid}_j"/>'
             f'<input semantic="INV_BIND_MATRIX" source="#{cid}_ibm"/></joints>'
             f'<vertex_weights count="{nv}"><input semantic="JOINT" source="#{cid}_j" offset="0"/>'
             f'<input semantic="WEIGHT" source="#{cid}_w" offset="1"/>'
             f'<vcount>{" ".join("1" for _ in range(nv))}</vcount>'
             f'<v>{" ".join(f"{int(j)} 0" for j in joints)}</v></vertex_weights>'
             f'</skin></controller></library_controllers>')

    roots = [b for b, (_l, p) in enumerate(mesh.bones) if b == 0 or p == b or p >= nb]

    def joint_local(b, m):
        # the Z-up -> Y-up rotation is baked into root joints (no wrapper node):
        # Blender's COLLADA importer mishandles animated joints under a rotated parent
        return exporters.YUP @ m if b in roots else m

    # ---- animations (concatenated timeline)
    if anims:
        locals_ = []   # per joint: list of 4x4 per global key
        times, clips = [], []
        start = 0.0
        for a in anims:
            ktimes, t, q = exporters.clip_keys(mesh, a["anim"], a["fps"])
            clips.append((a["name"], start, start + ktimes[-1]))
            for k in range(len(ktimes)):
                times.append(start + ktimes[k])
                locals_.append([joint_local(b, exporters.trs(t[k, b], q[k, b])) for b in range(nb)])
            start += ktimes[-1] + 1.0 / a["fps"]   # one-tick gap between clips
        times = np.array(times)
        X.append("<library_animations>")
        animated = []
        for b in range(nb):
            aid = f"{jid[b]}_anim"
            mats = np.array([fr[b] for fr in locals_])
            if b != 0 and np.allclose(mats, mats[0], atol=1e-7):
                continue
            animated.append(b)
            n = len(times)
            X.append(f'<animation id="{aid}">'
                     f'<source id="{aid}_in"><float_array id="{aid}_in_a" count="{n}">{_f(times)}</float_array>'
                     f'<technique_common><accessor source="#{aid}_in_a" count="{n}" stride="1">'
                     f'<param name="TIME" type="float"/></accessor></technique_common></source>'
                     f'<source id="{aid}_out"><float_array id="{aid}_out_a" count="{16 * n}">'
                     + " ".join(_mat(m) for m in mats) +
                     f'</float_array><technique_common><accessor source="#{aid}_out_a" count="{n}" stride="16">'
                     f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                     f'<source id="{aid}_interp"><Name_array id="{aid}_interp_a" count="{n}">'
                     + " ".join("LINEAR" for _ in range(n)) +
                     f'</Name_array><technique_common><accessor source="#{aid}_interp_a" count="{n}" stride="1">'
                     f'<param name="INTERPOLATION" type="name"/></accessor></technique_common></source>'
                     f'<sampler id="{aid}_s"><input semantic="INPUT" source="#{aid}_in"/>'
                     f'<input semantic="OUTPUT" source="#{aid}_out"/>'
                     f'<input semantic="INTERPOLATION" source="#{aid}_interp"/></sampler>'
                     f'<channel source="#{aid}_s" target="{jid[b]}/transform"/></animation>')
        X.append("</library_animations>")
        X.append("<library_animation_clips>")
        for i, (cname, start, end) in enumerate(clips):
            X.append(f'<animation_clip id="{name}_clip{i:03d}" name="{escape(cname)}" start="{start:.6g}" end="{end:.6g}">'
                     + "".join(f'<instance_animation url="#{jid[b]}_anim"/>' for b in animated)
                     + "</animation_clip>")
        X.append("</library_animation_clips>")

    # ---- scene
    X.append(f'<library_visual_scenes><visual_scene id="{name}_scene" name="{name}">')
    children = {b: [] for b in range(nb)}
    for b, (_l, p) in enumerate(mesh.bones):
        if b not in roots:
            children[p].append(b)

    def emit(b):
        X.append(f'<node id="{jid[b]}" name="{jsid[b]}" sid="{jsid[b]}" type="JOINT">'
                 f'<matrix sid="transform">{_mat(joint_local(b, exporters.trs(pose.t[b], pose.q[b])))}</matrix>')
        for c in children[b]:
            emit(c)
        X.append("</node>")

    for r in roots:
        emit(r)
    X.append(f'<node id="{name}_meshnode" name="{name}_mesh" type="NODE">'
             f'<instance_controller url="#{cid}">'
             + "".join(f"<skeleton>#{jid[r]}</skeleton>" for r in roots) +
             "<bind_material><technique_common>"
             + "".join(
                 f'<instance_material symbol="{("mat%02d" % m) if m >= 0 else "untextured"}" '
                 f'target="#{name}_{("mat%02d" % m) if m >= 0 else "untextured"}">'
                 f'<bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
                 for m in mats_used) +
             "</technique_common></bind_material></instance_controller></node>")
    X.append(f'</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#{name}_scene"/></scene>')
    X.append("</COLLADA>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
