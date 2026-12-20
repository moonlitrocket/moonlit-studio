# Moonlit Studio, the Blink step.
#   find: looks for the two eyes on the body's face and proposes their outlines
#   make: builds the blink shapes from the outlines and writes the body with them, for the page to play
#
# blender -b --factory-startup --python blink.py -- find <body.glb> <info.json> [debug.png]
#   guides: where the eyebrows and the edges of the eyes are, for the page's warnings while the lines are drawn
# blender -b --factory-startup --python blink.py -- guides <body.glb> <eyes.json>
# blender -b --factory-startup --python blink.py -- make <body.glb> <eyes.json> <out.glb> [<parts>]
#   with <parts> the character gets real eyes (realeyes.py), kept in <parts>.blend and .npz for the downloads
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
L.import_file(glb)
model = L.one_mesh(list(bpy.data.objects), "Character")
if mode == "find":
    L.step("Looking for the eyes")
    with open(rest[2], encoding="utf-8") as f:
        info = json.load(f)
    eyes, found = B.find_eyes(model, info.get("neck"), rest[3] if len(rest) > 3 else None)
    if eyes is None:
        L.fail("No face was found on the body. Join the head first.")
    if found:
        L.step("Finding the edges of the eyelids")
        import realeyes
        eyes = realeyes.propose_on(model, eyes, glb + "_look.png")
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
    real = rest[4] if len(rest) > 4 else None
    try:
        eyes = B.from_lines(eyes)
    except ValueError as problem:
        L.fail("The lines cannot be used: %s." % problem)
    # what the page plays is the head alone, with small pictures: quick to load. The downloads get the whole body.
    points = [p for e in eyes.values() for p in [e["inner"], e["outer"]] + e["upper"] + e["lower"]]
    wide = max(abs(e["outer"][0] - e["inner"][0]) for e in eyes.values())
    floor = min(p[2] for p in points) - 4.5 * wide
    L.head_only(model, floor)
    moved = {}
    if real:
        import realeyes
        try:
            gone = realeyes.make(model, eyes, real + "_look.png")
        except ValueError as problem:
            L.fail("The lines cannot be used: %s." % problem)
        realeyes.save(real, gone)
    else:
        L.step("Shaping the eyelids")
        try:
            moved = B.add_blink(model, eyes)
        except ValueError as problem:
            L.fail("The lines cannot be used: %s." % problem)
        if min(moved.values()) < 4:
            L.fail("The lines are not on the face: no skin was found above the %s eye. Draw its two lines again."
                   % ("left" if moved.get("L", 0) < 4 else "right"))
    L.step("Saving the model")
    L.preview_glb(rest[3])
    print("RESULT " + json.dumps({"eyes": eyes, "moved": moved, "triangles": len(model.data.loop_triangles)}), flush=True)
