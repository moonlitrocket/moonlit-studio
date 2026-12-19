# Moonlit Studio, clothes step: takes off the piece of clothing that was put on last. Runs on clothed.blend.
#
# blender -b <clothed.blend> --python clothes_remove.py -- <out.glb> <out.blend>
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

out_glb, out_blend = sys.argv[sys.argv.index("--") + 1:][:2]
L.step("Taking the last piece off")
pieces = sorted([o for o in bpy.data.objects if o.name.startswith("Clothes")], key=lambda o: int(o.name[7:] or 0))
if not pieces:
    L.fail("The character wears no clothes.")
bpy.data.objects.remove(pieces[-1], do_unlink=True)
arm = bpy.data.objects["Skeleton"]

L.step("Saving the model")
bpy.ops.object.select_all(action="DESELECT")
for o in bpy.data.objects:
    if o is arm or o.name == "Character" or o.name.startswith("Clothes"):
        o.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                          export_animations=False)
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("RESULT " + json.dumps({"pieces": len(pieces) - 1}), flush=True)
