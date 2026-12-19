# Moonlit Studio, the knife: cuts a model along a flat plane and removes what lies past it.
# The knife is a round blade (a middle point, the way it faces and its size): only what the blade reaches is cut,
# so the rest of the model is never touched, and the cut edge is one clean flat line. The cut is left open,
# ready to be joined.
#
# blender -b --factory-startup --python cut.py -- <model.glb> <out.glb> <params.json>
#   params.json: {"point": [x, y, z], "normal": [x, y, z], "radius": r}   in the model's own axes (Z up);
#   the normal points to the side that is removed
import json
import os
import sys
from collections import deque

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

src, out, params_path = sys.argv[sys.argv.index("--") + 1:][:3]
with open(params_path, encoding="utf-8") as f:
    params = json.load(f)
P = Vector(params["point"])
N = Vector(params["normal"]).normalized()
R = float(params["radius"])

bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the model")
model = L.one_mesh(L.import_file(src), "Model")
M = model.matrix_world
inv = M.inverted()
p = inv @ P                                             # the blade in the mesh's own space
n = (M.to_3x3().transposed() @ N).normalized()
r = R / max(M.to_scale())

L.step("Cutting")
bm = bmesh.new()
bm.from_mesh(model.data)
total = len(bm.verts)
near = {v for v in bm.verts if (v.co - p).length < r}
if not near:
    L.fail("The knife does not touch the model. Move it onto the part you want to cut.")
faces = {f for v in near for f in v.link_faces}
geom = list(faces | {e for f in faces for e in f.edges} | {v for f in faces for v in f.verts})
done = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=p, plane_no=n, clear_outer=False, clear_inner=False)
edge = {g for g in done["geom_cut"] if isinstance(g, bmesh.types.BMVert)}
if not edge:
    L.fail("The knife does not cut through anything there. Move it into the part you want to cut.")


def side(v):
    return (v.co - p).dot(n)


past, behind = set(), set()
for v in edge:
    for e in v.link_edges:
        o = e.other_vert(v)
        if o not in edge:
            (past if side(o) > 0 else behind).add(o)
if not past:
    L.fail("Nothing lies past the knife there. Flip it or move it.")
# everything joined to the far side of the cut goes; the cut line itself is the wall that is never crossed
gone = set(past)
queue = deque(past)
while queue:
    v = queue.popleft()
    for e in v.link_edges:
        o = e.other_vert(v)
        if o not in gone and o not in edge:
            gone.add(o)
            queue.append(o)
if gone & behind:
    L.fail("The knife does not go all the way through. Make it bigger, or move it so the whole part is inside the circle.")

L.step("Removing the cut-off piece")
# loose pieces that sat inside the cut-off piece (eyes, teeth, a hair band) go with it
G = np.array([v.co[:] for v in gone])
low, high = G.min(0), G.max(0)
seen = set(gone) | edge
for start in bm.verts:
    if start in seen or side(start) <= 0:
        continue
    piece, queue = [start], deque([start])
    seen.add(start)
    touches = False
    while queue:
        v = queue.popleft()
        for e in v.link_edges:
            o = e.other_vert(v)
            if o in edge:
                touches = True
            elif o not in seen:
                seen.add(o)
                piece.append(o)
                queue.append(o)
    if touches:
        continue
    C = np.array([v.co[:] for v in piece])
    if (C.min(0) >= low).all() and (C.max(0) <= high).all():
        gone.update(piece)
left = total - len(gone)
if left < 200:
    L.fail("That would cut the whole model away. Flip the knife to remove the other side.")
removed = len(gone)
bmesh.ops.delete(bm, geom=list(gone), context="VERTS")
bm.to_mesh(model.data)
bm.free()
model.data.update()

L.step("Saving the model")
L.export_glb(model, out)
print("RESULT " + json.dumps({"removed": removed, "share": removed / max(1, total), "edge": len(edge)}), flush=True)
