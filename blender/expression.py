# Moonlit Studio, the Expressions step: expressions for the character (faces.py), and the head that plays them.
#
# blender -b --factory-startup --python expression.py -- <body.glb> <info.json> <eyes.json | -> <mouth.json | -> <pins.json | -> <blink.glb | -> <out.glb> <out.npz>
#   eyes: the eye outlines of the Blink step, "-" looks for them. mouth: its five points, "-" looks for them.
#   pins: places of the face that were set by hand (faces.SPOTS).
#   blink: the head the Blink step made, so both can be played together; "-" takes the head of the body.
#   out.glb has the single pieces of the expressions as shapes: the page mixes them (RECIPE) with the user's sliders.
#   out_teeth.json: what teeth.py needs to show the teeth and the tongue in any shape (the preview head has none).
#   out.npz keeps what the downloads need to get the same shapes.
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blinklib as B
import faces
import studio_lib as L


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


glb, info, eyes, mouth, pins, blink, out, kept = sys.argv[sys.argv.index("--") + 1:]
L.step("Reading the model")
bpy.ops.wm.read_factory_settings(use_empty=True)
L.import_file(glb)
model = L.one_mesh(list(bpy.data.objects), "Character")
if eyes == "-":
    L.step("Looking for the eyes")
    eyes, found = B.find_eyes(model, read(info).get("neck"))
    if not eyes or not found:
        L.fail("The eyes were not found on this face. Do the Blink step first: its lines show where they are.")
else:
    try:
        eyes = B.snap_eyes(model, B.from_lines(read(eyes)))
    except ValueError as problem:
        L.fail("The lines of the Blink step cannot be used: %s." % problem)
L.step("Looking for the mouth")
mouth, found = faces.mouth_of(model, eyes, None if mouth == "-" else read(mouth))
L.step("Fitting Google's face onto this one")
wide = sum(sum((a - b) ** 2 for a, b in zip(e["inner"], e["outer"])) ** .5 for e in eyes.values()) / 2
pins = faces.spots_of(model, None if pins == "-" else read(pins), wide)
face = faces.build(model, eyes, mouth, pins)
faces.save(kept, face)
if "teeth" in face:
    with open(os.path.splitext(kept)[0] + "_teeth.json", "w", encoding="utf-8") as f:
        f.write(str(face["teeth"]))
L.step("Making the expressions")
if blink != "-":
    bpy.data.objects.remove(model, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=blink)
    bpy.context.view_layer.update()
else:
    L.head_only(model, min(p[2] for e in eyes.values() for p in e["lower"]) - 4.5 * face["wide"])
meshes = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: (o.name != "Character", -len(o.data.vertices)))     # (the lids of the blink can have more points than the face)
names, opens = faces.add(meshes[0], meshes[1:], face, pieces=True)
L.step("Saving the model")
L.preview_glb(out, normals=False)
print("RESULT " + json.dumps({"mouth": mouth, "found": bool(found), "eyes": eyes, "names": names, "opens": bool(opens), "spots": dict(zip(faces.SPOTS, face["spots"].tolist())),
                              "pins": list(pins or {}), "recipe": faces.RECIPE, "middle": face["middle"], "wide": float(face["wide"])}), flush=True)
