# Moonlit Studio: one more smoothing pass over a finished join (the "Smooth the join more" button).
# Each pass does two things round the join line, and can be run again for more:
#   shape   a light relax of the neck's skin right at the line (a crease or small step between the two models goes);
#           each pass reaches a little further
#   colour  direction by direction round the neck, the body's skin just under the line is compared with the head's skin
#           just over it, and the difference is painted into the body's picture, fading out down the neck
#           (hair at the back of the neck is left out of the comparison)
# The head is not recoloured and its face is never moved.
#
# blender -b --factory-startup --python smooth.py -- <out folder with joined.glb and join_info.json>
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

out_dir = sys.argv[sys.argv.index("--") + 1]
with open(os.path.join(out_dir, "join_info.json"), encoding="utf-8") as f:
    info = json.load(f)
seam, seam_b, r = info["seam"], info["seam_body"], info["neck_r"]
cx, cy = info["centre"]
passes = info.get("passes", 0) + 1

DOWN, UP = 0.4, 0.3         # the neck's skin is looked for this many neck radii below / above the line
PAINT = 0.8                 # the colour pass fades out this many neck radii below the line
TURNS = 90                  # directions round the neck

bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the joined model")
model = L.one_mesh(L.import_file(os.path.join(out_dir, "joined.glb")), "Joined")
frame = Matrix(info["frame"]) if info.get("frame") else None        # a hand join: work with the hand pointing up, as join.py did
if frame is not None:
    model.data.transform(frame)
    model.data.update()
me = model.data
V = L.coords(model)
ang = np.arctan2(V[:, 1] - cy, V[:, 0] - cx)
rad = np.hypot(V[:, 0] - cx, V[:, 1] - cy)
z = V[:, 2]
turn = np.floor((ang + math.pi) / (2 * math.pi) * TURNS).astype(int) % TURNS


def round_blur(values, reach=2):
    """Smooths a list that goes round the neck"""
    kernel = np.arange(1, reach + 2, dtype=float)
    kernel = np.concatenate([kernel, kernel[-2::-1]])
    return sum(np.roll(values, s) * k for s, k in zip(range(-reach, reach + 1), kernel)) / kernel.sum()


# the neck's own radius in every direction at the line (the inner surface: a braid beside the neck lies further out)
close = (np.abs(z - seam) < 0.12 * r) & (rad < 1.7 * r)
ring = np.full(TURNS, np.nan)
for t in range(TURNS):
    got = rad[close & (turn == t)]
    if len(got) >= 3:
        ring[t] = np.percentile(got, 30)
if np.isnan(ring).all():
    L.fail("The join line was not found in the model.")
have = ~np.isnan(ring)
centres = -math.pi + (np.arange(TURNS) + 0.5) * 2 * math.pi / TURNS
ring = round_blur(np.interp(centres, centres[have], ring[have], period=2 * math.pi))
neck = rad < 1.3 * ring[turn]                 # the neck's skin, not hair that hangs beside it

# ---- shape: even the neck's width across the join
L.step("Smoothing the shape")
low, high = seam_b - DOWN * r, seam + UP * r
band = neck & (z > low) & (z < high)
rows = max(int((high - low) / (r / 14)), 8)
row = np.clip(((z[band] - low) / (high - low) * rows).astype(int), 0, rows - 1)
flat = row * TURNS + turn[band]
# the neck's skin in each grid cell is its innermost surface: hair and braids that touch the neck lie outside it and
# must neither be measured nor moved
inner = np.full(rows * TURNS, np.inf)
np.minimum.at(inner, flat, rad[band])
skin = rad[band] < inner[flat] * 1.10 + 0.02 * r
band_ids = np.nonzero(band)[0][skin]
band = np.zeros(len(V), bool)
band[band_ids] = True
row, flat = row[skin], flat[skin]
# a light relax of the neck's skin right at the line: takes out a crease or a small step between the two models.
# Each pass reaches a little further from the line. (Evening out the neck's width over a longer distance was tried
# and taken out: it put ripples into a neck that was already clean.)
edges = np.empty(len(me.edges) * 2, np.int32)
me.edges.foreach_get("vertices", edges)
edges = edges.reshape(-1, 2)
reach_r = min(0.10 + 0.04 * passes, 0.3) * r
mid = (seam + seam_b) / 2
weight = np.zeros(len(V))
weight[band] = np.clip(1 - np.abs(z[band] - mid) / reach_r, 0, 1)
line = weight > 0
edges = edges[line[edges[:, 0]] | line[edges[:, 1]]]
links = np.maximum(np.bincount(edges.ravel(), minlength=len(V)), 1)[:, None]
before = V[line].copy()
for _ in range(6):
    mean = np.stack([np.bincount(edges[:, 0], V[edges[:, 1], a], len(V)) + np.bincount(edges[:, 1], V[edges[:, 0], a], len(V))
                     for a in range(3)], 1) / links
    V[line] += 0.5 * weight[line, None] * (mean[line] - V[line])
moved = float(np.linalg.norm(V[line] - before, axis=1).max()) if line.any() else 0.0
L.set_coords(model, V)
print("SHAPE biggest move {:.5f} ({:.1f}% of the neck radius)".format(moved, 100 * moved / r), flush=True)

# ---- colour: paint the difference across the line into the body's picture
painted = False
if me.uv_layers and any(L.base_node(m) for m in me.materials):
    L.step("Blending the skin colour")
    me.calc_loop_triangles()
    n_tri = len(me.loop_triangles)
    tri_loops = np.empty(n_tri * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    tri_loops = tri_loops.reshape(-1, 3)
    tri_mat = np.empty(n_tri, np.int32)
    me.loop_triangles.foreach_get("material_index", tri_mat)
    loop_vert = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_vert)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    tri_vert = loop_vert[tri_loops]
    body_tri = tri_mat < info["body_materials"]
    images = {}

    def picture(mi):
        if mi not in images:
            node = L.base_node(me.materials[mi])
            images[mi] = (node, L.pixels(node.image)) if node and node.image.size[0] else None
        return images[mi]

    def colours(tris):
        """The picture colour under every corner of these triangles (and which are known)"""
        rgb = np.zeros((len(tris), 3, 3), np.float32)
        known = np.zeros(len(tris), bool)
        for mi in np.unique(tri_mat[tris]):
            pic = picture(int(mi))
            if pic is None:
                continue
            sel = tri_mat[tris] == mi
            px = pic[1]
            h, w = px.shape[:2]
            u = uv[tri_loops[tris[sel]]]
            x = np.clip((u[..., 0] % 1.0) * w, 0, w - 1).astype(int)
            y = np.clip((u[..., 1] % 1.0) * h, 0, h - 1).astype(int)
            rgb[sel] = px[y, x, :3]
            known[sel] = True
        return rgb, known

    tz = z[tri_vert]
    t_neck = neck[tri_vert].all(1)
    over = np.nonzero(~body_tri & t_neck & (tz.min(1) > seam - 1e-6) & (tz.max(1) < seam + 0.18 * r))[0]
    under = np.nonzero(body_tri & t_neck & (tz.max(1) < seam_b + 1e-6) & (tz.min(1) > seam_b - 0.18 * r))[0]
    o_rgb, o_known = colours(over)
    u_rgb, u_known = colours(under)
    o_rgb, o_turn = o_rgb[o_known].reshape(-1, 3), turn[tri_vert[over[o_known]]].ravel()
    u_rgb, u_turn = u_rgb[u_known].reshape(-1, 3), turn[tri_vert[under[u_known]]].ravel()
    # only skin on the head's side: hair at the back of the neck must not be painted onto the body
    if len(o_rgb) and len(u_rgb):
        skin = np.median(u_rgb, 0)
        o_skin = np.abs(o_rgb - skin).max(1) < 0.16
        diff = np.full((TURNS, 3), np.nan)
        for t in range(TURNS):
            a, b = o_rgb[o_skin & (o_turn == t)], u_rgb[u_turn == t]
            if len(a) >= 8 and len(b) >= 8:
                diff[t] = np.median(a, 0) - np.median(b, 0)
        have = ~np.isnan(diff[:, 0])
        if have.sum() >= 0.2 * TURNS:
            diff = np.stack([round_blur(np.interp(centres, centres[have], diff[have, a], period=2 * math.pi), 3) for a in range(3)], 1)
            diff = np.clip(diff, -0.2, 0.2)
            biggest = float(np.abs(diff).max())
            # every body triangle near the line, down to where the paint fades out
            reach = np.clip((1.7 - rad / ring[turn]) / 0.5, 0, 1)        # fades out sideways as well (onto the shoulders)
            paint = np.nonzero(body_tri & (reach[tri_vert] > 0).any(1) & (tz.max(1) > seam_b - PAINT * r) & (tz.min(1) < seam + 1e-6))[0]
            fade = np.clip((z[tri_vert[paint]] - (seam_b - PAINT * r)) / (PAINT * r), 0, 1)
            fade = fade * fade * (3 - 2 * fade) * reach[tri_vert[paint]]
            corner = diff[turn[tri_vert[paint]]] * fade[..., None]          # triangles x 3 corners x rgb
            for mi in np.unique(tri_mat[paint]):
                pic = picture(int(mi))
                if pic is None:
                    continue
                node, px = pic
                h, w = px.shape[:2]
                sel = tri_mat[paint] == mi
                u = uv[tri_loops[paint[sel]]]                                # triangles x 3 x 2
                # points spread over each triangle, close enough to reach every pixel under it
                longest = np.abs(u - np.roll(u, 1, 1)).max((1, 2)) * max(w, h)
                spots, value = [], []
                for steps, lo_, hi_ in ((4, -1, 3), (8, 3, 7), (16, 7, 15), (40, 15, 39), (120, 39, 1e9)):
                    pick = (longest > lo_) & (longest <= hi_)
                    if not pick.any():
                        continue
                    shares = np.array([(i, j, steps - i - j) for i in range(steps + 1) for j in range(steps + 1 - i)], np.float32) / steps
                    spots.append(np.einsum("sk,tkc->tsc", shares, u[pick]).reshape(-1, 2))
                    value.append(np.einsum("sk,tkc->tsc", shares, corner[sel][pick]).reshape(-1, 3))
                spots, value = np.concatenate(spots), np.concatenate(value)
                x = np.clip((spots[:, 0] % 1.0) * w, 0, w - 1).astype(int)
                y = np.clip((spots[:, 1] % 1.0) * h, 0, h - 1).astype(int)
                x0, x1, y0, y1 = max(x.min() - 4, 0), min(x.max() + 5, w), max(y.min() - 4, 0), min(y.max() + 5, h)
                size = (y1 - y0, x1 - x0)
                at = (y - y0) * size[1] + (x - x0)
                hits = np.bincount(at, minlength=size[0] * size[1]).reshape(size).astype(np.float32)
                add = np.stack([np.bincount(at, value[:, a], size[0] * size[1]).reshape(size) for a in range(3)], -1).astype(np.float32)

                def box(a):
                    """3 x 3 blur, to fill the pixels between the points"""
                    p = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2))
                    return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3))

                for _ in range(2):
                    add, hits = box(add), box(hits)
                change_px = add / np.maximum(hits, 1e-6)[..., None] * (hits > 0)[..., None]
                px[y0:y1, x0:x1, :3] = np.clip(px[y0:y1, x0:x1, :3] + change_px, 0, 1)
                fresh = bpy.data.images.new("{}_Blend{}".format(me.materials[mi].name, passes), w, h, alpha=True)
                fresh.pixels.foreach_set(px.ravel())
                fresh.filepath_raw = os.path.join(out_dir, "body_colour_{}_blend{}.png".format(me.materials[mi].name.replace(" ", "_"), passes))
                fresh.file_format = "PNG"
                fresh.save()
                node.image = fresh
                painted = True
            print("COLOUR biggest change at the line {:.3f} (0-1), {} of {} directions had skin on both sides".format(
                biggest, int(have.sum()), TURNS), flush=True)

L.step("Saving the joined model")
me.shade_smooth()
if frame is not None:
    model.data.transform(frame.inverted())
    model.data.update()
L.export_glb(model, os.path.join(out_dir, "joined.glb"))
info["passes"] = passes
with open(os.path.join(out_dir, "join_info.json"), "w", encoding="utf-8") as f:
    json.dump(info, f)
print("RESULT " + json.dumps({"passes": passes, "shape_moved_percent": round(100 * moved / r, 2), "colour_blended": painted}), flush=True)
