# Moonlit Studio, the Blink step.
#   find: looks for the two eyes on the body's face and proposes their outlines
#   make: builds the blink shapes from the outlines and writes the body with them, for the page to play
#
# blender -b --factory-startup --python blink.py -- find <body.glb> <info.json> [debug.png]
#   guides: where the eyebrows and the edges of the eyes are, for the page's warnings while the lines are drawn
# blender -b --factory-startup --python blink.py -- guides <body.glb> <eyes.json>
# blender -b --factory-startup --python blink.py -- make <body.glb> <eyes.json> <out.glb>
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blinklib as B
import studio_lib as L

rest = sys.argv[sys.argv.index("--") + 1:]
mode, glb = rest[0], rest[1]
L.step("Reading the model")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
model = L.one_mesh(list(bpy.data.objects), "Character")
if mode == "find":
    L.step("Looking for the eyes")
    with open(rest[2], encoding="utf-8") as f:
        info = json.load(f)
    eyes, found = B.find_eyes(model, info.get("neck"), rest[3] if len(rest) > 3 else None)
    if eyes is None:
        L.fail("No face was found on the body. Join the head first.")
    L.step("Looking for the eyebrows")
    print("RESULT " + json.dumps({"eyes": eyes, "found": bool(found), "guides": B.guides(model, eyes)}), flush=True)
elif mode == "guides":
    L.step("Looking for the eyebrows")
    with open(rest[2], encoding="utf-8") as f:
        eyes = B.from_lines(json.load(f))
    print("RESULT " + json.dumps({"guides": B.guides(model, B.snap_eyes(model, eyes))}), flush=True)
else:
    with open(rest[2], encoding="utf-8") as f:
        eyes = json.load(f)
    L.step("Shaping the eyelids")
    try:
        eyes = B.from_lines(eyes)
        moved = B.add_blink(model, eyes)
    except ValueError as problem:
        L.fail("The lines cannot be used: %s." % problem)
    if min(moved.values()) < 4:
        L.fail("The lines are not on the face: no skin was found above the %s eye. Draw its two lines again."
               % ("left" if moved.get("L", 0) < 4 else "right"))
    L.step("Saving the model")
    # what the page plays is the head alone, with small pictures: quick to load. The downloads get the whole body.
    import numpy as np
    points = [p for e in eyes.values() for p in [e["inner"], e["outer"]] + e["upper"] + e["lower"]]
    wide = max(abs(e["outer"][0] - e["inner"][0]) for e in eyes.values())
    floor = min(p[2] for p in points) - 4.5 * wide
    bpy.ops.object.select_all(action="DESELECT")
    model.select_set(True)
    bpy.context.view_layer.objects.active = model
    z = (L.coords(model) @ np.array(model.matrix_world)[:3, :3].T + np.array(model.matrix_world)[:3, 3])[:, 2]
    model.data.vertices.foreach_set("select", (z < floor).tolist())
    for poly in model.data.polygons:
        poly.select = False
    for edge in model.data.edges:
        edge.select = False
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    model.data.vertices.foreach_set("select", (z < floor).tolist())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for image in bpy.data.images:
        if image.size[0] > 2048 or image.size[1] > 2048:
            k = 2048 / max(image.size)
            image.scale(max(1, int(image.size[0] * k)), max(1, int(image.size[1] * k)))
    bpy.ops.export_scene.gltf(filepath=rest[3], export_format="GLB", use_selection=True, export_yup=True,
                              export_morph=True, export_morph_normal=True, export_animations=False)
    print("RESULT " + json.dumps({"eyes": eyes, "moved": moved, "triangles": len(model.data.loop_triangles)}), flush=True)
