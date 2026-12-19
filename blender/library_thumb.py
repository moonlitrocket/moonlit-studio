# Moonlit Studio, library: makes the small picture of a library part (the model seen from the front).
# blender -b --factory-startup --python library_thumb.py -- <model.glb> <out.png>
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Making the picture")
bpy.ops.import_scene.gltf(filepath=src)
points = [o.matrix_world @ Vector(c) for o in bpy.data.objects if o.type == "MESH" for c in o.bound_box]
low = Vector([min(p[i] for p in points) for i in range(3)])
high = Vector([max(p[i] for p in points) for i in range(3)])
mid, size = (low + high) / 2, high - low

scene = bpy.context.scene
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(cam)
cam.data.type = "ORTHO"
cam.data.ortho_scale = max(size.x, size.z) * 1.12
cam.location = (mid.x, low.y - 10, mid.z)          # a model faces -Y, so the camera stands in front of it
cam.rotation_euler = (math.radians(90), 0, 0)
cam.data.clip_end = 100
scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_specular_highlight = False      # (with it, cloth looks like leather)
scene.display.shading.color_type = "TEXTURE"
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 384
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("RESULT " + json.dumps({"ok": os.path.isfile(out)}), flush=True)
