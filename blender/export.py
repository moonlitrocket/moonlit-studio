# Moonlit Studio, last step: writes the finished character (body, skeleton, clothes) as one FBX file, at rest.
# Runs on posed.blend or clothed.blend. The pictures are written next to the FBX first, so they can travel inside it.
#
# With a GLB as the second argument it writes that model instead (the body as it is, without a skeleton).
# With blink=<eyes.json> the body gets its two blink shapes first (EyeBlink_L, EyeBlink_R: morph targets in Unreal).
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
rest = [a for a in rest if not a.startswith("blink=")]
out_path = rest[0]
if len(rest) > 1:
    L.step("Reading the model")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=rest[1])
if blink:
    L.step("Adding the blink")
    import blinklib
    with open(blink, encoding="utf-8") as f:
        eyes = json.load(f)
    body = bpy.data.objects.get("Character") if len(rest) == 1 else None
    if body is None:
        body = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    blinklib.add_blink(body, eyes)
if out_path.lower().endswith(".glb"):
    L.step("Writing the GLB")
    arm = bpy.data.objects.get("Skeleton") if len(rest) == 1 else None
    bpy.ops.object.select_all(action="DESELECT")
    meshes = 0
    for o in bpy.data.objects:
        if o is arm or o.name == "Character" or o.name.startswith("Clothes") or (arm is None and o.type == "MESH"):
            o.select_set(True)
            meshes += o.type == "MESH"
    bpy.context.view_layer.objects.active = arm or bpy.context.selected_objects[0]
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                              export_morph=True, export_animations=False)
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
bpy.ops.object.select_all(action="DESELECT")
meshes = 0
for o in bpy.data.objects:
    if o is arm or o.name == "Character" or o.name.startswith("Clothes") or (arm is None and o.type == "MESH"):
        o.select_set(True)
        meshes += o.type == "MESH"
bpy.context.view_layer.objects.active = arm or bpy.context.selected_objects[0]
bpy.ops.export_scene.fbx(filepath=out_path, use_selection=True, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False,
                         bake_anim=False, mesh_smooth_type="FACE", path_mode="COPY", embed_textures=True,
                         use_armature_deform_only=True)
print("RESULT " + json.dumps({"meshes": int(meshes), "bones": len(arm.data.bones) if arm else 0, "size": os.path.getsize(out_path)}), flush=True)
