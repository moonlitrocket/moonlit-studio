# Moonlit Studio, clothes step: takes off one piece of clothing (or the one that was put on last). Runs on clothed.blend.
#
# blender -b <clothed.blend> --python clothes_remove.py -- <out.glb> <out.blend> [object name]
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layers
import studio_lib as L

out_glb, out_blend, name = (sys.argv[sys.argv.index("--") + 1:] + ["last"])[:3]
L.step("Taking the piece off")
pieces = sorted([o for o in bpy.data.objects if o.name.startswith("Clothes")], key=lambda o: int(o.name[7:] or 0))
if not pieces:
    L.fail("The character wears no clothes.")
piece = pieces[-1] if name == "last" else next((o for o in pieces if o.name == name), None)
if piece is None:
    L.fail("This piece is not on the character any more.")
bpy.data.objects.remove(piece, do_unlink=True)
layers.arrange(bpy.data.objects["Character"], layers.pieces())      # what lay over it goes back to its own shape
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
print("RESULT " + json.dumps({"pieces": len(pieces) - 1, "list": layers.listed()}), flush=True)
