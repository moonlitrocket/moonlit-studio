# Moonlit Studio, body step: changes the size of the body (and everything already joined onto it).
# The feet stay on the same ground and the body stays centred.
# blender -b --factory-startup --python resize.py -- <model.glb> <out.glb> <width> <depth> <height>
import json
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
factor = [float(v) for v in sys.argv[sys.argv.index("--") + 3:][:3]]
bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the body")
model = L.one_mesh(L.import_file(src), "Model")
L.step("Changing its size")
V = L.coords(model)
low, high = V.min(0), V.max(0)
mid = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
for i in range(3):
    V[:, i] = mid[i] + (V[:, i] - mid[i]) * factor[i]
L.set_coords(model, V)
L.step("Saving the model")
L.export_glb(model, out)
print("RESULT " + json.dumps({"factor": factor}), flush=True)
