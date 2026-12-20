# Moonlit Studio, clothes step: covers the spots the user painted where skin still shows through the clothes.
# Runs on clothed.blend (the character at rest, wearing its clothes).
#
# In every painted spot: first the cloth is lifted to lie just outside the skin; then any skin that still reaches
# the cloth (a small bump between two cloth points) is pressed in just under it. Only the painted spots change,
# and their edges are eased so no step shows.
#
# blender -b <clothed.blend> --python cover.py -- <params.json> <out.glb> <out.blend>
#   params.json: {"points": [[x, y, z, radius], ...]}   in the page's axes
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layers
import studio_lib as L

params_path, out_glb, out_blend = sys.argv[sys.argv.index("--") + 1:][:3]
with open(params_path, encoding="utf-8") as f:
    spots = [((p[0], -p[2], p[1]), p[3]) for p in json.load(f)["points"]]      # the page's axes to Blender's
skin = bpy.data.objects.get("Character")
cloths = sorted([o for o in bpy.data.objects if o.name.startswith("Clothes")], key=lambda o: o.name)
arm = bpy.data.objects["Skeleton"]
if skin is None or not cloths:
    L.fail("The character wears no clothes.")
if not spots:
    L.fail("Paint over the spots first.")


def world(obj):
    M = np.array(obj.matrix_world)
    return L.coords(obj) @ M[:3, :3].T + M[:3, 3], M


def back(obj, V, M):
    inv = np.linalg.inv(M)
    L.set_coords(obj, V @ inv[:3, :3].T + inv[:3, 3])


def tree_of(V, obj):
    return BVHTree.FromPolygons([Vector(v) for v in V], [tuple(p.vertices) for p in obj.data.polygons])


def painted(V):
    """How much every point is painted: 1 in the middle of a spot, easing to 0 at its edge"""
    kd = KDTree(len(V))
    for i, v in enumerate(V):
        kd.insert(v, i)
    kd.balance()
    w = np.zeros(len(V))
    for at, r in spots:
        for _, i, d in kd.find_range(at, r):
            t = min(1.0, 2.0 * (1.0 - d / r))              # the inner half of the brush counts in full
            w[i] = max(w[i], t * t * (3 - 2 * t))
    return w


L.step("Reading the painted spots")
S, Ms = world(skin)
height = float(S[:, 2].max() - S[:, 2].min())
GAP = 0.002 * height
ws = painted(S)
pick = np.where(ws > 0)[0]
if not len(pick):
    L.fail("The painted spots are not on the character. Paint on the skin that shows.")
skin_tree = tree_of(S, skin)

L.step("Lifting the cloth over the skin")
cloth_moved = 0
cloth_data = []
for c in cloths:
    own = layers.home(c)                                   # its own shape, before it was lifted over other clothes
    C, Mc = world(c)
    before = C.copy()
    wc = painted(C)
    for i in np.where(wc > 0)[0]:
        loc, normal, _, dist = skin_tree.find_nearest(Vector(C[i]))
        if loc is None or dist > 0.04 * height:
            continue
        out = float((Vector(C[i]) - loc) @ normal)        # how far outside the skin this cloth point is
        if out < GAP:
            C[i] += np.array(normal) * min(GAP - out, 0.02 * height) * wc[i]
            cloth_moved += 1
    back(c, C, Mc)
    layers.home(c, own + (C - before) @ np.linalg.inv(Mc)[:3, :3].T)
if len(cloths) > 1 and cloth_moved:
    layers.arrange(skin, layers.pieces(), True)                  # a lifted lower piece must not come through the upper one
cloth_data = [(world(c)[0], c) for c in cloths]

L.step("Pressing the skin in under the cloth")
normals = np.empty(len(S) * 3)
skin.data.vertices.foreach_get("normal", normals)
normals = normals.reshape(-1, 3) @ Ms[:3, :3].T
trees = [tree_of(C, c) for C, c in cloth_data]
move = np.zeros((len(S), 3))
for i in pick:
    v = Vector(S[i])
    best = None
    for tree in trees:
        hit = tree.find_nearest(v)
        if hit[0] is not None and (best is None or hit[3] < best[3]):
            best = hit
    if best is None or best[3] > 0.03 * height:
        continue                                           # no cloth near here: nothing to hide under
    n = np.array(best[1])
    if n @ normals[i] < 0:
        n = -n                                             # the cloth's outside, whichever way its faces were made
    above = float((S[i] - np.array(best[0])) @ n)          # > -GAP: the skin reaches (or passes) the cloth
    if above > -GAP:
        move[i] = -n * (above + GAP) * ws[i]
# ease the edge: points next to a pressed-in point follow part of the way, so no step shows
edges = np.empty(len(skin.data.edges) * 2, np.int64)
skin.data.edges.foreach_get("vertices", edges)
edges = edges.reshape(-1, 2)
core = np.linalg.norm(move, axis=1)
for _ in range(3):
    total = np.zeros_like(move)
    count = np.zeros(len(S))
    for a, b in ((0, 1), (1, 0)):
        np.add.at(total, edges[:, a], move[edges[:, b]])
        np.add.at(count, edges[:, a], 1)
    mean = total / np.maximum(count, 1)[:, None]
    softer = np.linalg.norm(mean, axis=1) > np.linalg.norm(move, axis=1)
    move[softer] = 0.6 * mean[softer]
    keep = core > 0
    move[keep] = np.where((np.linalg.norm(move[keep], axis=1) < core[keep])[:, None], move[keep] / np.maximum(np.linalg.norm(move[keep], axis=1), 1e-12)[:, None] * core[keep][:, None], move[keep])
skin_moved = int((np.linalg.norm(move, axis=1) > 1e-7).sum())
back(skin, S + move, Ms)

L.step("Saving the model")
bpy.ops.object.select_all(action="DESELECT")
for o in bpy.data.objects:
    if o is arm or o is skin or o in cloths:
        o.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                          export_animations=False)
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("RESULT " + json.dumps({"skin": skin_moved, "cloth": cloth_moved, "painted": int(len(pick)),
                              "most": float(np.linalg.norm(move, axis=1).max() / height), "pieces": len(cloths)}), flush=True)
