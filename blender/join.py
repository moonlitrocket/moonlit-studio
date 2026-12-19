# Moonlit Studio: joins a part (a head, or a hand) onto a body model. Works on any two models (no skeleton needed).
#
# A HAND is joined by the same steps as a head, with the wrist in the place of the neck: both models are first turned
# so that the hand's own direction (wrist to fingers) points straight up, which makes the hand "the head" and the arm
# "the neck"; everything is cut and bent only near the wrist; the HAND's skin colour is moved to the arm's (a head
# keeps its colour and the body changes); at the end the model is turned back. params.json: "kind": "hand".
#
# The steps, in the words of a head:
#   1. the head is put where the user placed it on the page
#   2. the join line is found: the narrowest level of the head model's neck (the user can move it up or down)
#   3. the head loses everything below the line; the body loses everything above it (its old head, if it has one)
#   4. the body's neck is bent, over a few cm, onto the size and shape of the head's neck (the head never changes)
#   5. the two open rings are sewn together with a thin strip, so it is ONE surface with smooth shading across it
#   6. the body's skin colour is moved to the head's skin colour (measured on both sides of the join)
#
# blender -b --factory-startup --python join.py -- <body.glb> <head.glb> <params.json> <out folder>
# params.json: {"matrix": [16 numbers, the head's three.js world matrix], "seam": up/down as a share of head height,
#               "colour": true/false}
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

body_path, head_path, params_path, out_dir = sys.argv[sys.argv.index("--") + 1:][:4]
with open(params_path, encoding="utf-8") as f:
    P = json.load(f)
notes = []
KIND = P.get("kind", "head")
HAND = KIND == "hand"
PART, LIMB = ("hand", "wrist") if HAND else ("head", "neck")

GAP = 0.06          # the sewn strip's height, as a share of the neck's radius
BLEND = 1.4         # the body's neck is bent over this many neck radii below the join
BINS = 120          # directions round the neck


# ---------------------------------------------------------------------------------------------------------------------
def walk_loops(edges):
    """Closed rings of vertices from a set of edges"""
    edges = [e for e in edges if e.is_valid and e.link_faces]
    by_vert = {}
    for e in edges:
        for v in e.verts:
            by_vert.setdefault(v, []).append(e)
    used, loops = set(), []
    for first in edges:
        if first in used:
            continue
        used.add(first)
        chain, es, closed = [first.verts[0], first.verts[1]], [first], False
        while True:
            v = chain[-1]
            nxt = next((e for e in by_vert[v] if e not in used), None)
            if nxt is None:
                break
            used.add(nxt)
            es.append(nxt)
            other = nxt.other_vert(v)
            if other is chain[0]:
                closed = True
                break
            chain.append(other)
        if closed and len(chain) >= 6:
            xy = np.array([(v.co.x, v.co.y) for v in chain])
            x, y = xy[:, 0], xy[:, 1]
            cross = x * np.roll(y, -1) - np.roll(x, -1) * y
            area = cross.sum() / 2
            if abs(area) < 1e-12:
                continue
            cx = ((x + np.roll(x, -1)) * cross).sum() / (6 * area)
            cy = ((y + np.roll(y, -1)) * cross).sum() / (6 * area)
            loops.append({"verts": chain, "edges": es, "xy": xy, "area": area, "centre": np.array([cx, cy])})
    return loops


def inside(xy, p):
    """Is point p inside the ring xy?"""
    x, y = xy[:, 0], xy[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    hit = ((y > p[1]) != (y2 > p[1])) & (p[0] < (x2 - x) * (p[1] - y) / (y2 - y + 1e-30) + x)
    return bool(hit.sum() % 2)


def ring_radius(xy, c):
    """The ring's radius in every direction round c (smoothed), as a function of the angle"""
    ang = np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0])
    rad = np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1])
    idx = np.floor((ang + math.pi) / (2 * math.pi) * BINS).astype(int) % BINS
    total = np.bincount(idx, rad, BINS)
    count = np.bincount(idx, minlength=BINS)
    centres = -math.pi + (np.arange(BINS) + 0.5) * 2 * math.pi / BINS
    have = count > 0
    vals = np.interp(centres, centres[have], total[have] / count[have], period=2 * math.pi)
    kernel = np.array([1, 2, 3, 2, 1], float)
    vals = sum(np.roll(vals, s) * k for s, k in zip((-2, -1, 0, 1, 2), kernel)) / kernel.sum()
    return lambda a: np.interp(a, centres, vals, period=2 * math.pi)


def order_ring(loop, c):
    """The ring's vertices going anticlockwise (seen from above), starting at the smallest angle round c"""
    verts = loop["verts"] if loop["area"] > 0 else loop["verts"][::-1]
    ang = [math.atan2(v.co.y - c[1], v.co.x - c[0]) for v in verts]
    start = int(np.argmin(ang))
    return verts[start:] + verts[:start]


def dress_new_faces(bm, faces):
    """New faces (caps) take the picture position and material of the old face next to them"""
    uv = bm.loops.layers.uv.active
    new = set(faces)
    for f in faces:
        f.smooth = True
        for loop in f.loops:
            old = next((l for l in loop.vert.link_loops if l.face not in new), None)
            if old is not None:
                f.material_index = old.face.material_index
                if uv is not None:
                    loop[uv].uv = old[uv].uv


def cap(bm, loops):
    edges = [e for lp in loops for e in lp["edges"] if e.is_valid and len(e.link_faces) == 1]
    if not edges:
        return
    try:
        made = bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]
        dress_new_faces(bm, made)
    except Exception as error:      # a hole that will not fill is only left open
        print("cap failed:", error, flush=True)


def mark_band(ring, layer, ok):
    """Marks the surface that is joined to the ring (walking from point to point) while ok(point) holds: the neck's
    own skin next to the join, never hair or a braid that only passes close by"""
    seen, stack = set(ring), list(ring)
    while stack:
        v = stack.pop()
        v[layer] = 1.0
        for edge in v.link_edges:
            other = edge.other_vert(v)
            if other not in seen and ok(other):
                seen.add(other)
                stack.append(other)


def marked(obj, name):
    a = np.zeros(len(obj.data.vertices), np.float32)
    obj.data.attributes[name].data.foreach_get("value", a)
    return a > 0.5


def to_lab(rgb):
    rgb = rgb.astype(np.float32)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], np.float32)
    Mi = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]], np.float32)
    lin = np.clip(xyz @ Mi.T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055).astype(np.float32)


_pixel_cache = {}


def skin_samples(obj, vmask):
    """The picture colours under the corners of the faces whose vertices are in vmask"""
    me = obj.data
    if not me.uv_layers:
        return np.zeros((0, 3), np.float32)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    fmat = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", fmat)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    lmat = np.repeat(fmat, lt)
    got = []
    for mi, mat in enumerate(me.materials):
        node = L.base_node(mat)
        if node is None or node.image.size[0] == 0:
            continue
        sel = (lmat == mi) & vmask[lv]
        if not sel.any():
            continue
        if node.image.name not in _pixel_cache:
            _pixel_cache[node.image.name] = L.pixels(node.image)
        px = _pixel_cache[node.image.name]
        h, w = px.shape[:2]
        x = np.clip((uv[sel, 0] % 1.0) * w, 0, w - 1).astype(int)
        y = np.clip((uv[sel, 1] % 1.0) * h, 0, h - 1).astype(int)
        got.append(px[y, x, :3])
    return np.concatenate(got) if got else np.zeros((0, 3), np.float32)


def middle(lab):
    """The usual colour and its spread, ignoring odd pixels (a beard's edge, a shadow)"""
    med = np.median(lab, 0)
    spread = 1.4826 * np.median(np.abs(lab - med), 0) + 1e-3
    return med.astype(np.float32), spread.astype(np.float32)


def skin_part(lab, like):
    """The join ring often runs through hair at the back of the neck, so the head's sample is part skin, part hair.
    Splits the sample into two colour groups; when they are clearly different, keeps the one nearer to 'like'
    (the other model's skin)."""
    if len(lab) < 200:
        return lab
    order = np.argsort(lab[:, 1] + lab[:, 2])            # by how warm the colour is
    mids = np.stack([lab[order[:len(lab) // 2]].mean(0), lab[order[len(lab) // 2:]].mean(0)])
    for _ in range(12):
        which = np.argmin(((lab[:, None, :] - mids[None]) ** 2).sum(-1), 1)
        if (which == 0).all() or (which == 1).all():
            return lab
        mids = np.stack([lab[which == 0].mean(0), lab[which == 1].mean(0)])
    if np.linalg.norm(mids[0] - mids[1]) < 9:
        return lab
    keep = int(np.argmin(np.linalg.norm(mids[:, 1:] - like[1:], axis=1)))       # nearer in hue, lightness aside
    part = lab[which == keep]
    return part if len(part) >= 0.12 * len(lab) else lab


# ---------------------------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the body")
body = L.one_mesh(L.import_file(body_path), "Body")
L.step("Reading the " + PART)
head = L.one_mesh(L.import_file(head_path), "Head")        # ("head" in this file is the part being joined on)

# the head goes where the user put it (the page works with Y up, Blender with Z up)
e = P["matrix"]
page = Matrix([[e[0], e[4], e[8], e[12]], [e[1], e[5], e[9], e[13]], [e[2], e[6], e[10], e[14]], [e[3], e[7], e[11], e[15]]])
turn = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
placed = turn @ page @ turn.inverted()
head.data.transform(placed)
if placed.determinant() < 0:
    head.data.flip_normals()
head.data.update()

# ---- the join line: the head model's neck (its narrowest level under the head; hanging hair is not followed)
L.step("Finding the " + LIMB)
Vh = L.coords(head)
frame = None
if HAND:
    wrist = L.find_wrist(Vh, L.triangles(head))
    if wrist is None:
        L.fail("The wrist of the hand model could not be found.")
    # turn both models so the hand points straight up: from here on the hand is "above" the arm
    frame = Vector(wrist["axis"]).rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
    head.data.transform(frame)
    body.data.transform(frame)
    head.data.update()
    body.data.update()
    Vh = L.coords(head)
    base = np.array(frame @ Vector(wrist["base"]))
    neck = {"x": float(base[0]), "y": float(base[1]), "z": float(base[2] + wrist["inset"]), "r": wrist["r"],
            "top": float(base[2] + wrist["inset"] + wrist["length"]), "found": "wrist"}
    z0 = float(base[2])
else:
    neck = L.find_neck(Vh, L.triangles(head))
    if neck is None:
        L.fail("The neck of the head model could not be found.")
    z0 = Vh[:, 2].min()
Vb = L.coords(body)
z1 = Vh[:, 2].max()
head_h = neck["top"] - neck["z"]            # chin-and-neck to the top of the hair (a hand: its length)
seam = neck["z"] + float(P.get("seam", 0.0)) * head_h
centre = np.array([neck["x"], neck["y"]])
REACH = 3.5 * neck["r"]                     # a hand is cut and bent only this near the wrist
# the body must reach the join line under the head
column = Vb[np.hypot(Vb[:, 0] - centre[0], Vb[:, 1] - centre[1]) < 1.5 * neck["r"]]
if HAND:
    column = column[np.abs(column[:, 2] - seam) < 6 * neck["r"]]
if len(column) == 0:
    L.fail("The hand is not on the arm. Move the hand so its wrist sits on the end of the arm." if HAND else
           "The head is not above the body. Move the head onto the body's neck.")
if column[:, 2].max() < seam + 0.02 * head_h:
    top = column[:, 2].max()
    seam = top - 0.04 * head_h
    # parts that only touch (both cut off neatly) need a little overlap to be sewn: the part is moved onto the body by
    # what is missing, as long as that is little
    lowest = neck.get("whole", z0) + 0.012 * head_h
    if seam < lowest:
        seam = min(top - 0.025 * head_h, lowest)
        need = lowest - seam
        if need <= 0.12 * head_h:
            head.data.transform(Matrix.Translation((0, 0, -need)))
            head.data.update()
            Vh = L.coords(head)
            for k in ("z", "top"):
                neck[k] -= need
            z0, z1 = z0 - need, z1 - need
            print("TOUCHING: the part was moved by {:.4f} to overlap".format(need), flush=True)
    notes.append("The arm ends before the hand's join line, so the join line was moved to the end of the arm." if HAND else
                 "The body's neck ends below the head's neck, so the join line was lowered to the top of the body.")
    if seam < z0 + 0.005 * head_h:
        L.fail("The hand does not touch the arm. Move the hand onto the end of the arm, so they overlap a little." if HAND else
               "The head does not touch the body. Move the head down onto the body's neck.")


def cut_geom(bm, z):
    """What the cutting plane may cut: everything (a head), or only what is near the wrist (a hand: the plane
    would also pass through a leg or the chest)"""
    if not HAND:
        return bm.verts[:] + bm.edges[:] + bm.faces[:]
    mid = Vector((centre[0], centre[1], z))
    faces = [f for f in bm.faces if (f.verts[0].co - mid).length < REACH]
    geom = set(faces)
    for f in faces:
        geom.update(f.edges)
        geom.update(f.verts)
    return list(geom)
print("SEAM z {:.4f}; head model from {:.4f} to {:.4f}; neck {}".format(seam, z0, z1, neck), flush=True)

# ---- the head loses its neck below the line (hair that hangs lower stays)
L.step("Cutting the " + PART)
bm = bmesh.new()
bm.from_mesh(head.data)
layer = bm.verts.layers.float.new("ringh")     # (made first: a new layer makes old vertex handles invalid)
band_layer = bm.verts.layers.float.new("bandh")
cut = bmesh.ops.bisect_plane(bm, geom=cut_geom(bm, seam), dist=1e-7, plane_co=(0, 0, seam),
                             plane_no=(0, 0, 1), clear_inner=False, clear_outer=False)
loops = walk_loops([g for g in cut["geom_cut"] if isinstance(g, bmesh.types.BMEdge)])
holding = [lp for lp in loops if inside(lp["xy"], centre)]
if not holding:
    bm.free()
    L.fail("The {} could not be cut at the {}. Try moving the join line.".format(PART, LIMB))
want = math.pi * neck["r"] ** 2
head_loop = min(holding, key=lambda lp: abs(math.log(abs(lp["area"]) / want)))
centre = head_loop["centre"]
neck_r = math.sqrt(abs(head_loop["area"]) / math.pi)
head_radius = ring_radius(head_loop["xy"], centre)
gone, stack = set(), []
for edge in head_loop["edges"]:
    for face in edge.link_faces:
        if face not in gone and face.calc_center_median().z < seam:
            gone.add(face)
            stack.append(face)
while stack:
    for edge in stack.pop().edges:
        for face in edge.link_faces:
            if face not in gone and face.calc_center_median().z < seam:
                gone.add(face)
                stack.append(face)
bmesh.ops.delete(bm, geom=list(gone), context="FACES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
for i, v in enumerate(order_ring(head_loop, centre)):
    v[layer] = i + 1
mark_band(head_loop["verts"], band_layer, lambda v: seam - 1e-6 < v.co.z < seam + 0.2 * neck_r and
          math.hypot(v.co.x - centre[0], v.co.y - centre[1]) < 1.2 * head_radius(math.atan2(v.co.y - centre[1], v.co.x - centre[0])))
bm.to_mesh(head.data)
bm.free()
head.data.update()
print("HEAD ring: {} points, radius {:.4f}; {} neck faces below the line removed".format(len(head_loop["verts"]), neck_r, len(gone)), flush=True)

# ---- the body loses everything above the line (a little lower, the gap the strip fills)
L.step("Cutting the body")
seam_b = seam - GAP * neck_r
bm = bmesh.new()
bm.from_mesh(body.data)
layer = bm.verts.layers.float.new("ringb")
band_layer = bm.verts.layers.float.new("bandb")
near_layer = bm.verts.layers.float.new("nearb")
cut = bmesh.ops.bisect_plane(bm, geom=cut_geom(bm, seam_b), dist=1e-7, plane_co=(0, 0, seam_b),
                             plane_no=(0, 0, 1), clear_inner=False, clear_outer=False)
loops = walk_loops([g for g in cut["geom_cut"] if isinstance(g, bmesh.types.BMEdge)])
holding = [lp for lp in loops if inside(lp["xy"], centre)]
if not holding:
    bm.free()
    L.fail("The hand's wrist is not inside the arm. Move the hand so its wrist sits on the end of the arm." if HAND else
           "The head's neck is not inside the body's neck. Move the head so its neck sits on the body's neck.")
body_loop = max(holding, key=lambda lp: abs(lp["area"]))
near_loops = [lp for lp in loops if np.linalg.norm(lp["centre"] - centre) < 2.5 * neck_r]
if body_loop not in near_loops:
    near_loops.append(body_loop)
if HAND:
    near_loops = [body_loop]        # only the arm itself: a thigh the hand hangs beside is never touched
far = 1.5 * head_h


def above(face):
    mid = face.calc_center_median()
    if HAND and (mid.z > seam_b + far or math.hypot(mid.x - centre[0], mid.y - centre[1]) > far):
        return False                # the arm's end (and an old hand on it) is near; nothing further away goes
    return mid.z > seam_b


gone, stack = set(), []
for lp in near_loops:
    for edge in lp["edges"]:
        for face in edge.link_faces:
            if face not in gone and above(face):
                gone.add(face)
                stack.append(face)
while stack:
    for edge in stack.pop().edges:
        for face in edge.link_faces:
            if face not in gone and above(face):
                gone.add(face)
                stack.append(face)
# and loose pieces of the old head that float above the line (eyes, teeth, hair shells)
seen = set(gone)
for first in ([] if HAND else bm.faces):
    if first in seen:
        continue
    mid = first.calc_center_median()
    if mid.z < seam_b or math.hypot(mid.x - centre[0], mid.y - centre[1]) > 3 * neck_r:
        continue
    piece, stack, floating = [first], [first], True
    seen.add(first)
    while stack:
        face = stack.pop()
        if min(v.co.z for v in face.verts) < seam_b - 0.3 * neck_r or len(piece) > 300000:
            floating = False
        for edge in face.edges:
            for other in edge.link_faces:
                if other not in seen:
                    seen.add(other)
                    piece.append(other)
                    stack.append(other)
    if floating:
        gone.update(piece)
old_head = len(gone)
bmesh.ops.delete(bm, geom=list(gone), context="FACES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
body_radius = ring_radius(body_loop["xy"], centre)
for i, v in enumerate(order_ring(body_loop, centre)):
    v[layer] = i + 1
# what is left of the old head below the line (the tip of a chin, a lock of hair) and is not part of the body goes
# too; a piece that is part of the body only has its hole closed
ring_verts = set(body_loop["verts"])
to_cap, scraps = [], []
for lp in near_loops:
    if lp is body_loop or not all(e.is_valid for e in lp["edges"]):
        continue
    piece, stack, of_body = set(), [], False
    for edge in lp["edges"]:
        for face in edge.link_faces:
            if face not in piece:
                piece.add(face)
                stack.append(face)
    while stack and not of_body:
        face = stack.pop()
        if len(piece) > 60000 or any(v in ring_verts for v in face.verts):
            of_body = True
            break
        for edge in face.edges:
            for other in edge.link_faces:
                if other not in piece:
                    piece.add(other)
                    stack.append(other)
    if of_body:
        to_cap.append(lp)
    else:
        scraps += [f for f in piece if f.is_valid]
if scraps:
    bmesh.ops.delete(bm, geom=list(set(scraps)), context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    print("OLD HEAD: {} leftover faces below the line removed".format(len(set(scraps))), flush=True)
cap(bm, to_cap)
mark_band(body_loop["verts"], band_layer, lambda v: seam_b - 0.3 * neck_r < v.co.z < seam_b + 1e-6 and
          math.hypot(v.co.x - centre[0], v.co.y - centre[1]) < 1.2 * body_radius(math.atan2(v.co.y - centre[1], v.co.x - centre[0])))
# the part of the body that is joined to the ring and near it: what may bend
mark_band(body_loop["verts"], near_layer, lambda v: seam_b - 1.05 * BLEND * neck_r < v.co.z < seam_b + 1e-6 and
          math.hypot(v.co.x - centre[0], v.co.y - centre[1]) < 2.0 * body_radius(math.atan2(v.co.y - centre[1], v.co.x - centre[0])))
bm.to_mesh(body.data)
bm.free()
body.data.update()
body_r = math.sqrt(abs(body_loop["area"]) / math.pi)
print("BODY ring: {} points, radius {:.4f}; {} faces above the line removed".format(len(body_loop["verts"]), body_r, old_head), flush=True)
ratio = body_r / neck_r
if ratio > 1.35 or ratio < 0.75:
    notes.append("The body's {0} is {1:.0f}% of the {2}'s {0} width at the join. A big difference like this can look "
                 "odd: try another {2} size or move the join line.".format(LIMB, ratio * 100, PART))

# ---- colours on both sides of the join (measured before anything is bent)
Vh = L.coords(head)
Vb = L.coords(body)


def polar(V):
    return np.arctan2(V[:, 1] - centre[1], V[:, 0] - centre[0]), np.hypot(V[:, 0] - centre[0], V[:, 1] - centre[1])


ang_h, rad_h = polar(Vh)
ang_b, rad_b = polar(Vb)
head_band = marked(head, "bandh")
body_band = marked(body, "bandb")
head_rgb = skin_samples(head, head_band)
body_rgb = skin_samples(body, body_band)
if os.environ.get("JOIN_DEBUG"):
    for tag, obj, rgb, band in (("head", head, head_rgb, head_band), ("body", body, body_rgb, body_band)):
        V_ = L.coords(obj)[band]
        print("DEBUG", tag, "band verts", int(band.sum()), "z", V_[:, 2].min().round(4), V_[:, 2].max().round(4),
              "rgb mean", rgb.mean(0).round(3), "median", np.median(rgb, 0).round(3),
              "p10", np.percentile(rgb, 10, 0).round(3), "p90", np.percentile(rgb, 90, 0).round(3),
              "materials", [(m.name, L.base_node(m).image.name, tuple(L.base_node(m).image.size)) for m in obj.data.materials if L.base_node(m)],
              "uv layers", [u.name for u in obj.data.uv_layers], flush=True)

# ---- the body's neck bends onto the head's neck
L.step("Shaping the " + LIMB)
depth = BLEND * neck_r
t = np.clip((Vb[:, 2] - (seam_b - depth)) / depth, 0, 1)
w = t * t * (3 - 2 * t)
q = rad_b / np.maximum(body_radius(ang_b), 1e-9)
w *= np.clip((2.0 - q) / 0.75, 0, 1)
if HAND:
    w *= marked(body, "nearb")              # only the arm that holds the ring
factor = 1 + (head_radius(ang_b) / np.maximum(body_radius(ang_b), 1e-9) - 1) * w
Vb[:, 0] = centre[0] + (Vb[:, 0] - centre[0]) * factor
Vb[:, 1] = centre[1] + (Vb[:, 1] - centre[1]) * factor
L.set_coords(body, Vb)

# ---- one mesh, sewn together
L.step("Sewing {} and body together".format(PART))
body_materials = len(body.data.materials)
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
head.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.join()
model = body
model.name = "Joined"
bm = bmesh.new()
bm.from_mesh(model.data)
ring_b_layer = bm.verts.layers.float.get("ringb")
ring_h_layer = bm.verts.layers.float.get("ringh")
ring_b = sorted((v for v in bm.verts if v[ring_b_layer] > 0.5), key=lambda v: v[ring_b_layer])
ring_h = sorted((v for v in bm.verts if v[ring_h_layer] > 0.5), key=lambda v: v[ring_h_layer])
uv_layer = bm.loops.layers.uv.active


def angles(ring):
    a = np.unwrap(np.array([math.atan2(v.co.y - centre[1], v.co.x - centre[0]) for v in ring]))
    a = np.maximum.accumulate(a)
    return list(a) + [a[0] + 2 * math.pi]


sewn = 0
if len(ring_b) >= 6 and len(ring_h) >= 6:
    look = {}
    for v in ring_b:
        lp = v.link_loops[0]
        look[v] = (lp.face.material_index, lp[uv_layer].uv.copy() if uv_layer else None)
    ab, ah = angles(ring_b), angles(ring_h)
    nb, nh = len(ring_b), len(ring_h)
    i = j = 0
    while i < nb or j < nh:
        if j >= nh or (i < nb and ab[i + 1] <= ah[j + 1]):
            corners = (ring_b[i % nb], ring_b[(i + 1) % nb], ring_h[j % nh])
            ref = ring_b[i % nb]
            i += 1
        else:
            corners = (ring_b[i % nb], ring_h[(j + 1) % nh], ring_h[j % nh])
            ref = ring_b[i % nb]
            j += 1
        if len(set(corners)) < 3:
            continue
        try:
            face = bm.faces.new(corners)
        except ValueError:
            continue
        face.smooth = True
        face.material_index = look[ref][0]
        if uv_layer:
            for lp in face.loops:
                lp[uv_layer].uv = look[ref][1]
        sewn += 1
else:
    notes.append("The {} rings could not be sewn; {} and body only overlap.".format(LIMB, PART))
# ease the surface across the join
for reach_low, reach_high, times in ((0.5, 0.12, 2), (0.12, 0.06, 5)):
    band = [v for v in bm.verts if seam_b - reach_low * neck_r < v.co.z < seam + reach_high * neck_r
            and math.hypot(v.co.x - centre[0], v.co.y - centre[1]) < 1.25 * neck_r]
    for _ in range(times):
        bmesh.ops.smooth_vert(bm, verts=band, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
bm.normal_update()
bm.to_mesh(model.data)
bm.free()
model.data.update()
model.data.shade_smooth()
for name in ("ringb", "ringh", "bandb", "bandh", "nearb"):
    if name in model.data.attributes:
        model.data.attributes.remove(model.data.attributes[name])
print("SEWN with {} triangles".format(sewn), flush=True)

# ---- skin colour: a head keeps its colour and the body takes it; a hand takes the arm's colour
colour = {"done": False}
if P.get("colour", True):
    L.step("Matching the skin colour")
    if len(head_rgb) < 50 or len(body_rgb) < 50:
        notes.append("Skin colour was not matched: one of the models has no colour picture at the {}.".format(LIMB))
    else:
        b_mid, _ = middle(to_lab(body_rgb))
        head_lab = skin_part(to_lab(head_rgb), b_mid)
        h_mid, h_spread = middle(head_lab)
        body_lab = skin_part(to_lab(body_rgb), h_mid)
        b_mid, b_spread = middle(body_lab)
        print("COLOUR kept {} of {} {} samples, {} of {} body samples".format(len(head_lab), len(head_rgb), PART, len(body_lab), len(body_rgb)), flush=True)
        colour.update(head=[round(float(v), 1) for v in h_mid], body=[round(float(v), 1) for v in b_mid],
                      difference=round(float(np.linalg.norm(h_mid - b_mid)), 1))
        print("COLOUR {} Lab {} body Lab {}".format(PART, h_mid.round(1), b_mid.round(1)), flush=True)
        if HAND:        # from: the colour now; to: the colour wanted
            from_mid, from_spread, to_mid, to_spread = h_mid, h_spread, b_mid, b_spread
            changing = model.data.materials[body_materials:]
        else:
            from_mid, from_spread, to_mid, to_spread = b_mid, b_spread, h_mid, h_spread
            changing = model.data.materials[:body_materials]
        diff = to_mid - from_mid
        if math.hypot(diff[1], diff[2]) > 24 or abs(diff[0]) > 55:
            notes.append("Skin colour was not matched: the colours at the join are too different to both be skin "
                         "(a sleeve, a glove, hair or a beard may cover the {}).".format(LIMB))
        else:
            cover = np.maximum(from_spread, np.array([6.0, 3.0, 3.0], np.float32)) * np.array([2.2, 1.6, 1.6], np.float32)
            gain = np.clip(to_spread / from_spread, 0.8, 1.25)
            for mat in changing:
                node = L.base_node(mat)
                if node is None or node.image.size[0] == 0:
                    continue
                px = _pixel_cache.get(node.image.name)
                if px is None:
                    px = L.pixels(node.image)
                rows = px.shape[0]
                for start in range(0, rows, 512):       # in strips, to keep memory low on big pictures
                    part = px[start:start + 512]
                    lab = to_lab(part[..., :3])
                    mask = np.clip(1.5 - (((lab - from_mid) / cover) ** 2).sum(-1), 0, 1)[..., None]
                    new = from_lab((lab - from_mid) * gain + to_mid)
                    part[..., :3] = part[..., :3] * (1 - mask) + new * mask
                w_, h_ = node.image.size
                fresh = bpy.data.images.new(mat.name + "_SkinMatched", w_, h_, alpha=True)
                fresh.pixels.foreach_set(px.ravel())
                fresh.filepath_raw = os.path.join(out_dir, "{}_colour_{}.png".format("hand" if HAND else "body", mat.name.replace(" ", "_")))
                fresh.file_format = "PNG"
                fresh.save()
                node.image = fresh
                colour["done"] = True

# what smooth.py needs to find the join again
with open(os.path.join(out_dir, "join_info.json"), "w", encoding="utf-8") as f:
    json.dump({"seam": float(seam), "seam_body": float(seam_b), "centre": [float(centre[0]), float(centre[1])],
               "neck_r": float(neck_r), "body_r": float(body_r), "body_materials": body_materials,
               "head_skin": colour.get("head"), "passes": 0, "kind": KIND,
               # a hand was joined with the models turned (the numbers above are in that turned space): the turn
               "frame": [list(row) for row in frame] if frame is not None else None}, f)
if frame is not None:
    model.data.transform(frame.inverted())
    model.data.update()

L.step("Saving the joined model")
out_glb = os.path.join(out_dir, "joined.glb")
L.export_glb(model, out_glb)
model.data.calc_loop_triangles()
print("RESULT " + json.dumps({
    "kind": KIND,
    "triangles": len(model.data.loop_triangles),
    "neck_ratio": round(ratio, 3),
    "sewn": sewn,
    "colour": colour,
    "notes": notes,
}), flush=True)
