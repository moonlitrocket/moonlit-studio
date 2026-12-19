# Moonlit Studio, clothes step. Runs on the pose step's posed.blend (the character at rest on its plain skeleton),
# or on clothed.blend when the character already wears something.
#   mode "place": finishes the placing the user started: size and place of the clothes are nudged until they lie
#                 as close round the posed body as they can. Nothing is saved; the nudge goes back to the page.
#   mode "pose":  bends the body's arms and legs into the pose of the clothes: every sleeve and trouser leg is a tube,
#                 and the bone inside it is turned (about its own joint) until it runs down the middle of that tube.
#                 Nothing is saved; the new pose goes back to the page.
#   mode "fit":   1. the body is bent into the user's pose (pose.json, the same sums the page does)
#                 2. where skin pokes through the clothes, the clothes move OUT (never more than CAP)
#                 3. every clothes point takes the bone weights of the skin under it
#                 4. the clothes are bent back to the rest pose with those weights, and bound to the skeleton
#                 so from then on the clothes bend with the body.
#
# blender -b <posed.blend> --python fit.py -- <posed.npz> <pose.json> <clothes.glb> <params.json> <out.glb> <out.blend>
# params.json: {"matrix": [16 numbers, the clothes' three.js world matrix], "mode": "fit" | "place"}
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

weights_path, pose_path, clothes_path, params_path, out_glb, out_blend = sys.argv[sys.argv.index("--") + 1:][:6]
with open(params_path, encoding="utf-8") as f:
    P = json.load(f)
MODE = P.get("mode", "fit")
pose = {}
if os.path.isfile(pose_path):
    with open(pose_path, encoding="utf-8") as f:
        pose = json.load(f)

L.step("Bending the body into your pose")
body = bpy.data.objects["Character"]
arm = bpy.data.objects["Skeleton"]
data = np.load(weights_path)
names = [str(n) for n in data["names"]]
order, top = data["order"].astype(np.int64), data["top"].astype(np.float64)
V = L.coords(body)
height = float(V[:, 2].max() - V[:, 2].min())
GAP = 0.002 * height            # the air left between skin and cloth
CAP = 0.035 * height            # the most a clothes point may move

# every bone's own turn: the page turns each bone about its own joint, in the world's directions
turns = {}
for name in names:
    turns[name] = np.eye(3)
    if name in pose:
        x, y, z, w = pose[name]
        turns[name] = np.array(Quaternion((w, x, -z, y)).to_matrix())    # the page's axes (Y up) to Blender's (Z up)
rest_head = {n: np.array(arm.data.bones[n].head_local) for n in names}
parent_of = {n: (arm.data.bones[n].parent.name if arm.data.bones[n].parent is not None else None) for n in names}
S = np.zeros((len(names), 4, 4))
world = {}


def bend():
    """Every bone's matrix in the pose (world: where the bone is; S: what it does to a point of the rest body)"""
    for i, name in enumerate(names):
        M = np.eye(4)
        M[:3, :3] = turns[name]
        if parent_of[name] in world:
            M[:3, 3] = rest_head[name] - rest_head[parent_of[name]]
            world[name] = world[parent_of[name]] @ M
        else:
            M[:3, 3] = rest_head[name]
            world[name] = M
        back = np.eye(4)
        back[:3, 3] = -rest_head[name]
        S[i] = world[name] @ back


bend()


def blend(order, top):
    """One matrix per point: its bones' matrices mixed by its weights"""
    M = np.zeros((len(order), 4, 4))
    for k in range(order.shape[1]):
        M += top[:, k, None, None] * S[order[:, k]]
    return M


M = blend(order, top)
Vp = np.einsum("nij,nj->ni", M[:, :3, :3], V) + M[:, :3, 3]
body.data.calc_loop_triangles()
tris = np.empty(len(body.data.loop_triangles) * 3, np.int64)
body.data.loop_triangles.foreach_get("vertices", tris)
tris = tris.reshape(-1, 3)
face_n = np.cross(Vp[tris[:, 1]] - Vp[tris[:, 0]], Vp[tris[:, 2]] - Vp[tris[:, 0]])
face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-20)
tree = BVHTree.FromPolygons(Vp.tolist(), tris.tolist())


def nearest(points):
    """For every point: the nearest place on the posed skin, its triangle, and how far OUTSIDE the skin it is"""
    n = len(points)
    loc, face = np.empty((n, 3)), np.empty(n, np.int64)
    for i, p in enumerate(points.tolist()):
        hit = tree.find_nearest(p)
        loc[i] = hit[0]
        face[i] = hit[2]
    away = points - loc
    out = np.einsum("ni,ni->n", away, face_n[face])
    far = np.linalg.norm(away, axis=1)
    return loc, face, np.where(out >= 0, far, -far), far


L.step("Reading the clothes")
before = set(bpy.data.objects)
cloth = L.one_mesh([o for o in L.import_file(clothes_path) if o.type == "MESH"], "Clothes")
for o in [o for o in bpy.data.objects if o not in before and o is not cloth]:
    bpy.data.objects.remove(o, do_unlink=True)
cloth.name = "Clothes%d" % len([o for o in bpy.data.objects if o.name.startswith("Clothes")])
e = P["matrix"]
page = Matrix([[e[c * 4 + r] for c in range(4)] for r in range(4)])
turn = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
placed = np.array(turn @ page @ turn.inverted())
C = L.coords(cloth) @ placed[:3, :3].T + placed[:3, 3]
if np.linalg.det(placed[:3, :3]) < 0:
    cloth.data.flip_normals()

if MODE == "pose":
    L.step("Reading the pose of the clothes")
    pick = C[::max(1, len(C) // 60000)]
    # every bone as a stick from its joint to the next one, with the body's own thickness round it
    NEXT = {"pelvis": "spine_01", "spine_03": "neck_01", "hand_l": "middle_metacarpal_l", "hand_r": "middle_metacarpal_r"}
    child = {}
    for n in names:
        kids = [k for k in names if parent_of[k] == n]
        child[n] = NEXT[n] if NEXT.get(n) in kids else (kids[0] if kids else None)
    index = {n: i for i, n in enumerate(names)}

    def sticks():
        a = np.array([world[n][:3, 3] for n in names])
        b = np.array([world[child[n]][:3, 3] if child[n] else world[n][:3, 3] for n in names])
        return a, b

    def off_stick(points, a, b):
        ab = b - a
        t = np.clip(((points - a) * ab).sum(1) / max(float(ab @ ab), 1e-12), 0, 1)
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)

    a0, b0 = np.array([rest_head[n] for n in names]), np.array([rest_head[child[n]] if child[n] else rest_head[n] for n in names])
    thick = np.full(len(names), 0.01 * height)
    main = order[:, 0]
    for i in range(len(names)):
        mine = V[main == i]
        if len(mine) > 30:
            thick[i] = max(float(np.median(off_stick(mine, a0[i], b0[i]))), 0.01 * height)

    def owner(points):
        """The bone each clothes point lies round: the nearest stick, counted in that bone's own thickness"""
        a, b = sticks()
        best = np.full(len(points), 1e9)
        who = np.zeros(len(points), np.int64)
        for i in range(len(names)):
            d = off_stick(points, a[i], b[i]) / thick[i]
            near = d < best
            best[near], who[near] = d[near], i
        return who

    def tube(name):
        """Where the clothes' tube round this bone points (from the bone's joint), or None when there is no tube"""
        a = world[name][:3, 3]
        b = world[child[name]][:3, 3]
        long = float(np.linalg.norm(b - a))
        d = (b - a) / long
        pts = pick[who == index[name]] - a
        if len(pts) < 150:
            return None
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        along, pu, pv = pts @ d, pts @ u, pts @ v
        aim, used = np.zeros(3), []
        for k in range(8):
            lo, hi = long * (0.2 + 0.1 * k), long * (0.3 + 0.1 * k)
            ring = (along >= lo) & (along < hi)
            if ring.sum() < 25:
                continue
            # a real tube goes all the way round the bone (a skirt or a cape past a leg does not)
            cu, cv = (pu[ring].min() + pu[ring].max()) / 2, (pv[ring].min() + pv[ring].max()) / 2
            angle = np.arctan2(pv[ring] - cv, pu[ring] - cu)
            if len(np.unique(((angle + np.pi) / (2 * np.pi) * 12).astype(int) % 12)) < 10:
                continue
            aim += (lo + hi) / 2 * d + cu * u + cv * v
            used.append(k)
        if len(used) < 5:               # a short cuff or the top of a pair of shorts says too little
            return None
        return aim / np.linalg.norm(aim), d

    def turn_bone(name, d, aim, most):
        axis = np.cross(d, aim)
        size = float(np.linalg.norm(axis))
        angle = min(float(np.arctan2(size, d @ aim)), most)
        if size < 1e-9 or angle < 1e-4:
            return 0.0
        R = np.array(Quaternion((axis / size).tolist(), angle).to_matrix())
        Gp = world[parent_of[name]][:3, :3] if parent_of[name] in world else np.eye(3)
        turns[name] = Gp.T @ R @ Gp @ turns[name]
        return angle

    changed = {}
    for level in (("upperarm_l", "upperarm_r", "thigh_l", "thigh_r"), ("lowerarm_l", "lowerarm_r", "calf_l", "calf_r")):
        L.step("Bending the " + ("arms and legs" if level[0].startswith("upper") else "forearms and shins") + " into the clothes")
        for _ in range(5):
            bend()
            who = owner(pick)
            for name in level:
                if name not in index or not child[name]:
                    continue
                found = tube(name)
                if found is not None:
                    changed[name] = changed.get(name, 0.0) + turn_bone(name, found[1], found[0], np.radians(30))
    new_pose = {}
    for name in names:
        q = Matrix(turns[name].tolist()).to_quaternion()
        if abs(q.w) < 0.999999:
            new_pose[name] = [q.x, q.z, -q.y, q.w]          # back to the page's axes
    print("RESULT " + json.dumps({"pose": new_pose, "turned": {n: round(float(np.degrees(a)), 1) for n, a in changed.items() if a > 0.003}}), flush=True)
    sys.exit(0)

if MODE == "place":
    L.step("Finding the best size and place")
    pick = C[::max(1, len(C) // 2500)]
    mid = (pick.min(0) + pick.max(0)) / 2

    def cost(a):
        pts = (pick - mid) * np.exp(a[0]) + mid + a[1:]
        signed = nearest(pts)[2]
        # skin through the cloth costs three times what loose cloth does; far-off cloth (a skirt, a tail) is capped
        return float(np.mean(np.where(signed < 0, 3 * np.minimum(-signed, 0.05 * height),
                                      np.minimum(np.abs(signed - GAP), 0.05 * height))))

    a = np.zeros(4)
    stride = np.array([0.05, 0.02 * height, 0.02 * height, 0.02 * height])
    best = cost(a)
    first = best
    # first the size is measured, not searched: the width of the piece near its lower edge (below any sleeves)
    # against the width of the body at the same height. A first guess that is far too small or too big sits
    # where every small step costs the same, so the steps below would never leave it.
    def middle_width(P, z, half, cx, gap):
        x = np.sort(P[np.abs(P[:, 2] - z) < half, 0])
        if len(x) < 8:
            return None
        cut = np.where(np.diff(x) > gap)[0]
        parts = np.split(x, cut + 1)
        part = min(parts, key=lambda q: 0.0 if q[0] <= cx <= q[-1] else min(abs(q[0] - cx), abs(q[-1] - cx)))
        return float(part[0]), float(part[-1])

    body_cx = float(np.median(Vp[:, 0]))
    every = C[::max(1, len(C) // 40000)]                # the piece in fine detail: a thin slice of it must not look torn
    for _ in range(3):
        pts = (every - mid) * np.exp(a[0]) + mid + a[1:]
        lo, hi = pts[:, 2].min(), pts[:, 2].max()
        z = lo + 0.2 * (hi - lo)
        # what counts as a gap in the piece grows with the piece, so a small piece made bigger stays in one part
        g = middle_width(pts, z, 0.04 * (hi - lo), float(np.median(pts[:, 0])), 0.06 * (hi - lo))
        w = middle_width(Vp, z, 0.01 * height, body_cx, 0.02 * height)
        if g is None or w is None or g[1] - g[0] < 1e-6:
            break
        grow = float(np.clip(1.08 * (w[1] - w[0]) / (g[1] - g[0]), 0.4, 4.0))
        a[0] += np.log(grow)
        a[1] += (w[0] + w[1]) / 2 - (g[0] + g[1]) / 2
    tall = (every[:, 2].max() - every[:, 2].min()) * np.exp(a[0])
    if tall > 1.1 * height or cost(a) > 1.5 * first:
        a = np.zeros(4)                                    # the measure went wrong: start from where the user put it
    best = cost(a)
    start, begin = float(a[0]), a.copy()
    for _ in range(7):
        moved = True
        while moved:
            moved = False
            for k in range(4):
                for way in (1, -1):
                    b = a.copy()
                    b[k] += way * stride[k]
                    if abs(b[0] - start) > 0.2 or np.abs(b[1:] - begin[1:]).max() > 0.12 * height:
                        continue
                    c = cost(b)
                    if c < best - 1e-9:
                        a, best, moved = b, c, True
        stride /= 2
    k = float(np.exp(a[0]))
    D = np.eye(4)
    D[:3, :3] *= k
    D[:3, 3] = mid + a[1:] - k * mid
    T = np.array(turn)
    Dp = np.linalg.inv(T) @ D @ T                       # in the page's axes
    print("RESULT " + json.dumps({"delta": [float(Dp[r, c]) for c in range(4) for r in range(4)], "size": k,
                                  "before": first / height, "after": best / height}), flush=True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ fit
FINE = 0.006 * height           # the longest edge the clothes may have while they are fitted


def finer():
    """A light piece of clothing has triangles so big that a muscle comes out through the middle of one while its three
    corners lie outside the skin: its long edges are halved until the cloth can follow the body. Pictures stay in place."""
    bm = bmesh.new()
    bm.from_mesh(cloth.data)
    was = len(bm.verts)
    for _ in range(7):
        long = [e for e in bm.edges if e.calc_length() > FINE]
        if not long or len(bm.verts) + len(long) > 500000:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    if len(bm.verts) > was:
        bm.to_mesh(cloth.data)
        if cloth.data.has_custom_normals:
            bpy.context.view_layer.objects.active = cloth
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        cloth.data.shade_smooth()
    bm.free()


L.set_coords(cloth, C)
ends = np.empty(len(cloth.data.edges) * 2, np.int64)
cloth.data.edges.foreach_get("vertices", ends)
if np.linalg.norm(C[ends[0::2]] - C[ends[1::2]], axis=1).max() > FINE:
    L.step("Making the cloth fine enough to follow the body")
    finer()
    C = L.coords(cloth)
count = len(C)
edges = np.empty(len(cloth.data.edges) * 2, np.int64)
cloth.data.edges.foreach_get("vertices", edges)
edges = edges.reshape(-1, 2)
ea = np.concatenate([edges[:, 0], edges[:, 1]])
eb = np.concatenate([edges[:, 1], edges[:, 0]])
degree = np.maximum(np.bincount(ea, minlength=count), 1)


def spread(values, passes):
    """Evens values out over the clothes' own surface (each point half itself, half its neighbours)"""
    values = values.copy()
    flat = values.reshape(count, -1)
    for _ in range(passes):
        for c in range(flat.shape[1]):
            if flat[:, c].any():
                flat[:, c] = 0.5 * flat[:, c] + 0.5 * np.bincount(ea, weights=flat[eb, c], minlength=count) / degree
    return values


L.step("Moving the clothes off the skin")
start = C.copy()
deep = 0
for turn_no in range(3):
    loc, face, signed, far = nearest(C)
    need = np.clip(GAP - signed, 0, None)
    too_deep = need > CAP                       # this far inside is not a poke: the piece is in the wrong place there
    deep = int(too_deep.sum())
    need[too_deep] = 0
    away = (C - loc) / np.maximum(far, 1e-9)[:, None]
    way = np.where((signed >= 0)[:, None], away, -away)                # always out of the skin
    way = np.where((far < 1e-7)[:, None], face_n[face], way)
    move = way * need[:, None]
    soft = spread(move, 4)                      # neighbours come along, so the cloth lifts as a hill, not as spikes
    grow = np.linalg.norm(soft, axis=1) > np.linalg.norm(move, axis=1)
    move[grow] = soft[grow]
    C += move
    total = C - start
    size = np.linalg.norm(total, axis=1)
    over = size > CAP
    C[over] = start[over] + total[over] * (CAP / size[over])[:, None]
moved = np.linalg.norm(C - start, axis=1)

L.step("Giving the clothes the body's bones")
loc, face, signed, far = nearest(C)
tri = tris[face]
A, B, Cc = Vp[tri[:, 0]], Vp[tri[:, 1]], Vp[tri[:, 2]]
v0, v1, v2 = B - A, Cc - A, loc - A
d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
bv = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
bw = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
bary = np.stack([np.clip(1 - bv - bw, 0, 1), bv, bw], 1)
bary /= bary.sum(1, keepdims=True)
dense = np.zeros((len(V), len(names)), np.float32)
np.put_along_axis(dense, order, top.astype(np.float32), 1)
W = np.zeros((count, len(names)), np.float32)
for k in range(3):
    W += bary[:, k, None].astype(np.float32) * dense[tri[:, k]]
del dense
W = spread(W, 6)
c_order = np.argsort(-W, axis=1)[:, :4]
c_top = np.take_along_axis(W, c_order, 1).astype(np.float64)
c_top /= np.maximum(c_top.sum(1, keepdims=True), 1e-12)

L.step("Binding the clothes to the skeleton")
Mc = blend(c_order, c_top)
rest = np.einsum("nij,nj->ni", np.linalg.inv(Mc), np.concatenate([C, np.ones((count, 1))], 1))[:, :3]
L.set_coords(cloth, rest)
cloth.matrix_world.identity()
cloth.vertex_groups.clear()
groups = [cloth.vertex_groups.new(name=n) for n in names]
for b in range(len(names)):
    for slot in range(4):
        mine = np.nonzero((c_order[:, slot] == b) & (c_top[:, slot] > 1e-4))[0]
        rounded = np.round(c_top[mine, slot], 3)
        for w in np.unique(rounded):
            if w > 0:
                groups[b].add(mine[rounded == w].tolist(), float(w), "ADD")
cloth.parent = arm
cloth.modifiers.new("Skeleton", "ARMATURE").object = arm

L.step("Saving the model")
bpy.ops.object.select_all(action="DESELECT")
for o in bpy.data.objects:
    if o is arm or o is body or o.name.startswith("Clothes"):
        o.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                          export_animations=False)
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("RESULT " + json.dumps({"points": count, "moved": int((moved > 0.25 * GAP).sum()), "most": float(moved.max() / height),
                              "deep": deep, "pieces": len([o for o in bpy.data.objects if o.name.startswith("Clothes")])}),
      flush=True)
