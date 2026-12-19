# Moonlit Studio: melts the brush-painted area of a finished join (the "Melt painted area" button).
# The page sends the brush strokes: points on the model, each with the brush's radius. Inside the paint, full in the
# middle of the stroke and fading to nothing at its edge:
#   shape    the surface is relaxed, so a step or ridge flattens out
#   colour   the colours are evened out over the surface itself (not over the picture), so skin on the head's picture
#            and skin on the body's picture run into each other; the change is then painted into both pictures
# Whatever is painted over is smeared (hair tips too), so paint only on the line.
#
# blender -b --factory-startup --python melt.py -- <out folder with joined.glb and melt.json>
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

out_dir = sys.argv[sys.argv.index("--") + 1]
with open(os.path.join(out_dir, "melt.json"), encoding="utf-8") as f:
    strokes = np.array(json.load(f)["points"], dtype=np.float64).reshape(-1, 4)
info_path = os.path.join(out_dir, "join_info.json")
info = {}
if os.path.isfile(info_path):
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
melts = info.get("melts", 0) + 1
if len(strokes) == 0:
    L.fail("Nothing is painted. Paint over the line with the brush first.")
# the page works with Y up, Blender with Z up
B = np.stack([strokes[:, 0], -strokes[:, 2], strokes[:, 1]], 1)
R = strokes[:, 3]

SHAPE_STEPS = 40
COLOUR_STEPS = 150

bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the joined model")
model = L.one_mesh(L.import_file(os.path.join(out_dir, "joined.glb")), "Joined")
me = model.data
V = L.coords(model)

# ---- how strongly each point of the model is painted (1 in the stroke's middle, 0 from its edge on)
L.step("Finding the painted area")
weight = np.zeros(len(V))
near = np.nonzero(((V >= (B - R[:, None]).min(0)) & (V <= (B + R[:, None]).max(0))).all(1))[0]
for start in range(0, len(near), 20000):
    part = near[start:start + 20000]
    d = np.linalg.norm(V[part][:, None, :] - B[None], axis=2) / R[None]
    f = np.clip((1 - d) / 0.5, 0, 1).max(1)
    weight[part] = f * f * (3 - 2 * f)
if not (weight > 0).any():
    L.fail("The paint does not touch the model.")

edges = np.empty(len(me.edges) * 2, np.int32)
me.edges.foreach_get("vertices", edges)
edges = edges.reshape(-1, 2)
edges = edges[(weight[edges[:, 0]] > 0) | (weight[edges[:, 1]] > 0)]
ids = np.unique(edges)                              # the painted points and the ring of points round them
local = np.searchsorted(ids, edges)
n = len(ids)
w = weight[ids]
links = np.maximum(np.bincount(local.ravel(), minlength=n), 1)[:, None]


def neighbours(X):
    """The mean of each point's neighbours"""
    return np.stack([np.bincount(local[:, 0], X[local[:, 1], a], n) + np.bincount(local[:, 1], X[local[:, 0], a], n)
                     for a in range(X.shape[1])], 1) / links


# ---- colour (measured before the shape moves): even it out over the surface, then paint the change in
painted_pictures = 0
if me.uv_layers and any(L.base_node(m) for m in me.materials):
    L.step("Melting the colours")
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    tri_loops = np.empty(count * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    tri_loops = tri_loops.reshape(-1, 3)
    tri_mat = np.empty(count, np.int32)
    me.loop_triangles.foreach_get("material_index", tri_mat)
    loop_vert = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_vert)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    tri_vert = loop_vert[tri_loops]
    pick = np.nonzero((weight[tri_vert] > 0).any(1))[0]
    t_loops, t_vert, t_mat = tri_loops[pick], tri_vert[pick], tri_mat[pick]
    t_local = np.searchsorted(ids, t_vert)
    rgb = np.zeros((len(pick), 3, 3), np.float32)
    known = np.zeros(len(pick), bool)
    pictures = {}
    for mi in np.unique(t_mat):
        node = L.base_node(me.materials[mi])
        if node is None or node.image.size[0] == 0:
            continue
        px = L.pixels(node.image)
        pictures[int(mi)] = (node, px)
        sel = t_mat == mi
        h, wd = px.shape[:2]
        u = uv[t_loops[sel]]
        rgb[sel] = px[np.clip((u[..., 1] % 1.0) * h, 0, h - 1).astype(int), np.clip((u[..., 0] % 1.0) * wd, 0, wd - 1).astype(int), :3]
        known[sel] = True
    if known.any():
        # each point's colour: the mean of the picture colours at its corners (a point on the join has corners on
        # both pictures)
        flat_local = t_local[known].ravel()
        seen = np.bincount(flat_local, minlength=n)
        colour = np.stack([np.bincount(flat_local, rgb[known].reshape(-1, 3)[:, a], n) for a in range(3)], 1) / np.maximum(seen, 1)[:, None]
        colour[seen == 0] = colour[seen > 0].mean(0)
        w_colour = np.where(seen > 0, w, 0.0)
        for _ in range(COLOUR_STEPS):
            colour += 0.5 * w_colour[:, None] * (neighbours(colour) - colour)
        # every corner moves to its point's new colour, by how strongly it is painted
        corner = ((colour[t_local] - rgb) * w_colour[t_local][..., None]).astype(np.float32)
        for mi, (node, px) in pictures.items():
            sel = t_mat == mi
            L.paint_change(px, uv[t_loops[sel]], corner[sel])
            h, wd = px.shape[:2]
            fresh = bpy.data.images.new("{}_Melt{}".format(me.materials[mi].name, melts), wd, h, alpha=True)
            fresh.pixels.foreach_set(px.ravel())
            fresh.filepath_raw = os.path.join(out_dir, "colour_{}_melt{}.png".format(me.materials[mi].name.replace(" ", "_"), melts))
            fresh.file_format = "PNG"
            fresh.save()
            node.image = fresh
            painted_pictures += 1

# ---- shape: relax the painted surface
L.step("Melting the shape")
X = V[ids].copy()
for _ in range(SHAPE_STEPS):
    X += 0.5 * w[:, None] * (neighbours(X) - X)
moved = float(np.linalg.norm(X - V[ids], axis=1).max())
V[ids] = X
L.set_coords(model, V)
print("MELT {} painted points, biggest move {:.5f}, {} pictures changed".format(int((w > 0).sum()), moved, painted_pictures), flush=True)

L.step("Saving the joined model")
me.shade_smooth()
L.export_glb(model, os.path.join(out_dir, "joined.glb"))
info["melts"] = melts
with open(info_path, "w", encoding="utf-8") as f:
    json.dump(info, f)
print("RESULT " + json.dumps({"melts": melts, "points": int((w > 0).sum()), "colour": painted_pictures > 0}), flush=True)
