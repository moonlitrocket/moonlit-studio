# Moonlit Studio, last step: writes the finished character (body, skeleton, clothes) as one FBX file, at rest.
# Runs on posed.blend or clothed.blend. The pictures are written next to the FBX first, so they can travel inside it.
#
# With a GLB as the second argument it writes that model instead (the body as it is, without a skeleton).
# With blink=<eyes.json> the body gets its two blink shapes first (EyeBlink_L, EyeBlink_R: morph targets in Unreal).
# With parts=<file> too, the real eyes the Blink step kept there are put in instead (realeyes.py); parts=new works them out again.
# With face=<face_parts.npz> it gets the expressions too (Smile, Sad, Angry ...) and a mouth that opens, with teeth and a tongue; face=<json with eyes and mouth> works them out again.
# With cut the skin and the lower clothes that lie well under other clothes are taken away (layers.py).
# With only=body or only=clothes just the body or just the clothes are written, each with the whole skeleton, so in
# another tool the clothes go back onto the body (or onto another body with the same skeleton) and move with it.
# An output name that ends in .glb writes a GLB instead of an FBX (asked for when there is a blink to put in it).
#
# blender -b <posed.blend | clothed.blend> --python export.py -- <out.fbx | out.glb> [blink=<eyes.json>]
# blender -b --python export.py -- <out.fbx | out.glb> <model.glb> [blink=<eyes.json>]
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

rest = sys.argv[sys.argv.index("--") + 1:]
blink = next((a[6:] for a in rest if a.startswith("blink=")), None)
parts = next((a[6:] for a in rest if a.startswith("parts=")), None)
expressions = next((a[5:] for a in rest if a.startswith("face=")), None)
strengths = next((a[4:] for a in rest if a.startswith("mix=")), None)          # how strong every part of the face moves
look = next((a[5:] for a in rest if a.startswith("look=")), None)               # the shape of the teeth and the tongue, see teeth.py
cut = "cut" in rest
only = next((a[5:] for a in rest if a.startswith("only=")), None)
rest = [a for a in rest if a != "cut" and not a.startswith(("blink=", "parts=", "face=", "mix=", "look=", "only="))]


def wanted(o, arm):
    """what goes into the file"""
    if o is arm:
        return True
    if arm is None:
        return o.type == "MESH"
    return (o.name == "Character" and only != "clothes") or (o.name.startswith("Clothes") and only != "body")
out_path = rest[0]
if len(rest) > 1:
    L.step("Reading the model")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    L.one_mesh(L.import_file(rest[1]), "Model")
if blink or expressions:
    import blinklib
    body = bpy.data.objects.get("Character") if len(rest) == 1 else None
    if body is None:
        body = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
if expressions:
    L.step("Getting the expressions ready")
    import faces
    mix = json.load(open(strengths, encoding="utf-8")) if strengths else None
    if expressions.endswith(".json"):           # (before the new eyes go in: the fit looks at the whole face)
        with open(expressions, encoding="utf-8") as f:
            known = json.load(f)
        outline = blinklib.from_lines(known["eyes"])
        face = faces.build(body, outline, faces.mouth_of(body, outline, known["mouth"])[0], known.get("pins"))
    else:
        import numpy as np
        face = dict(np.load(expressions))
if blink:
    L.step("Adding the blink")
    with open(blink, encoding="utf-8") as f:
        eyes = json.load(f)
    if parts:
        import realeyes
        if parts == "new":
            realeyes.make(body, blinklib.from_lines(eyes), os.path.splitext(out_path)[0] + "_look.png")
        else:
            realeyes.put_back(body, parts)
    else:
        blinklib.add_blink(body, eyes)
if expressions:
    L.step("Adding the expressions and the mouth")
    mouth = faces.add(body, [o for o in realeyes.parts() if o is not body] if blink and parts else [], face, mix, look=json.load(open(look, encoding="utf-8")) if look else None)[1]
if blink and parts and len(rest) == 1:
    realeyes.to_skeleton(body, bpy.data.objects["Skeleton"])
if expressions and mouth and len(rest) == 1:
    faces.to_skeleton(body, mouth)
if cut and len(rest) == 1:
    L.step("Taking away what is hidden under the clothes")
    import layers
    layers.cut_hidden(bpy.data.objects["Character"])
if out_path.lower().endswith(".glb"):
    L.step("Writing the GLB")
    arm = bpy.data.objects.get("Skeleton") if len(rest) == 1 else None
    bpy.ops.object.select_all(action="DESELECT")
    meshes = 0
    for o in bpy.data.objects:
        if wanted(o, arm):
            o.select_set(True)
            meshes += o.type == "MESH"
    bpy.context.view_layer.objects.active = arm or bpy.context.selected_objects[0]
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                              export_morph=True, export_morph_normal=not expressions, export_animations=False)   # (with many shapes they double the file)
    print("RESULT " + json.dumps({"meshes": int(meshes), "bones": len(arm.data.bones) if arm else 0, "size": os.path.getsize(out_path)}), flush=True)
    sys.exit(0)
L.step("Getting the pictures ready")
folder = os.path.join(os.path.dirname(out_path), "export_pictures")
os.makedirs(folder, exist_ok=True)
for i, image in enumerate(bpy.data.images):
    if image.type != "IMAGE" or not image.has_data and image.packed_file is None:
        continue
    image.filepath_raw = os.path.join(folder, "picture_%02d.png" % i)
    image.file_format = "PNG"
    try:
        image.save()
    except RuntimeError:
        pass                                    # a picture with nothing in it

L.step("Writing the FBX")
arm = bpy.data.objects.get("Skeleton") if len(rest) == 1 else None
if arm is not None and "root" in arm.data.bones:
    arm.name = "Armature"           # Unreal leaves out an object of this name, so "root" is the top bone, as in its own skeleton
bpy.ops.object.select_all(action="DESELECT")
meshes = 0
for o in bpy.data.objects:
    if wanted(o, arm):
        o.select_set(True)
        meshes += o.type == "MESH"
bpy.context.view_layer.objects.active = arm or bpy.context.selected_objects[0]
bpy.ops.export_scene.fbx(filepath=out_path, use_selection=True, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False,
                         bake_anim=False, mesh_smooth_type="FACE", path_mode="COPY", embed_textures=True,
                         use_armature_deform_only=True)
print("RESULT " + json.dumps({"meshes": int(meshes), "bones": len(arm.data.bones) if arm else 0, "size": os.path.getsize(out_path)}), flush=True)
