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
#                 With "tight" the piece first takes the shape of the body: what stands away from the skin comes in,
#                 what is inside comes out, and only its thickness and its small folds stay.
#
# blender -b <posed.blend> --python fit.py -- <posed.npz> <pose.json> <clothes.glb> <params.json> <out.glb> <out.blend>
# params.json: {"matrix": [16 numbers, the clothes' three.js world matrix], "mode": "fit" | "place" | "pose", "tight": true | false,
#               "kind": "clothes" | "hair" | "hat" | "glasses" | "shoe" | "glove", "side": "l" | "r" (shoes and gloves)}
# Hair, hats, glasses, shoes and gloves only take bones (and only lie on skin) of their own part of the body: the hair
# the head, the neck and the shoulders; a hat and glasses the head alone, and they never bend; a left shoe the left leg
# below the knee (the toes bend), a left glove the left hand and forearm. Fit leaves them exactly where the user put them;
# Auto place moves them (a shoe also gets the foot's length), but never changes the size of hair, hats or glasses.
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

weights_path, pose_path, clothes_path, params_path, out_glb, out_blend = sys.argv[sys.argv.index("--") + 1:][:6]
with open(params_path, encoding="utf-8") as f:
    P = json.load(f)
MODE = P.get("mode", "fit")
KIND = P.get("kind") if P.get("kind") in ("hair", "hat", "glasses", "shoe", "glove") else "clothes"
SIDE = "_r" if P.get("side") == "r" else "_l"
RIGID = KIND in ("hat", "glasses")             # one hard piece: it is only placed, never bent
LOOSE = 0.05 if KIND in ("hair", "hat") else 1.0    # how much Auto place pulls a piece in to the skin
TIGHT = bool(P.get("tight")) and MODE == "fit" and KIND in ("clothes", "glove")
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
weight_of = top                 # (how much each of them counts)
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


ids = np.arange(len(tris))        # which triangles of the skin are in the tree (all of them, until under_cloth() leaves some out)


def nearest(points):
    """For every point: the nearest place on the posed skin, its triangle, and how far OUTSIDE the skin it is"""
    n = len(points)
    loc, face = np.empty((n, 3)), np.empty(n, np.int64)
    for i, p in enumerate(points.tolist()):
        hit = tree.find_nearest(p)
        loc[i] = hit[0]
        face[i] = hit[2]
    face = ids[face]
    away = points - loc
    out = np.einsum("ni,ni->n", away, face_n[face])
    far = np.linalg.norm(away, axis=1)
    return loc, face, np.where(out >= 0, far, -far), far


ARM = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")


def under_cloth(C, faces):
    """Leaves out of the tree the skin the clothes only hang beside. The hem of a shirt is often nearer to a hand than to the
    hip; tied to that hand it would fly out with it. An arm (or the head) counts only where the clothes go round it."""
    global tree, ids
    main = order[:, 0]
    cloth_tree = BVHTree.FromPolygons(C.tolist(), faces.tolist())
    point_n = np.zeros_like(Vp)
    for k in range(3):
        for c in range(3):
            point_n[:, c] += np.bincount(tris[:, k], weights=face_n[:, c], minlength=len(Vp))
    point_n /= np.maximum(np.linalg.norm(point_n, axis=1, keepdims=True), 1e-20)
    drop = np.zeros(len(Vp), bool)
    for b, name in enumerate(names):
        if not name.startswith(ARM) and name != "head":
            continue
        mine = np.nonzero(main == b)[0]
        if len(mine) < 12:
            continue
        kids = [k for k in names if parent_of[k] == name]
        a = world[name][:3, 3]
        d = (world[kids[0]][:3, 3] if kids and name != "head" else Vp[mine].mean(0)) - a
        d /= max(float(np.linalg.norm(d)), 1e-12)
        along = (Vp[mine] - a) @ d
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        bins = ((along - along.min()) / (0.012 * height)).astype(int)
        for k in np.unique(bins):
            ring = mine[bins == k]
            q = Vp[ring] - Vp[ring].mean(0)
            part = ((np.arctan2(q @ v, q @ u) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
            covered, seen = 0, 0
            for s in range(12):
                some = ring[part == s]
                if not len(some):
                    continue
                some = some[::max(1, len(some) // 6)][:6]
                hits = 0
                for i in some.tolist():
                    p, n = Vector(Vp[i].tolist()), Vector(point_n[i].tolist())
                    # over the skin, or a little under it where the skin comes through
                    if cloth_tree.ray_cast(p, n, 0.08 * height)[0] is not None or cloth_tree.ray_cast(p, -n, 0.012 * height)[0] is not None:
                        hits += 1
                seen += 1
                covered += 2 * hits >= len(some)
            if covered < 0.65 * seen:
                drop[ring] = True
    if not drop.any():
        return
    tri_main = drop[tris].sum(1) >= 2
    pick = C[::max(1, len(C) // 4000)]
    touched = tri_main[nearest(pick)[1]].mean()
    if touched > 0.5:               # the piece itself belongs there: a mask, glasses, an elbow pad
        return
    ids = np.nonzero(~tri_main)[0]
    tree = BVHTree.FromPolygons(Vp.tolist(), tris[ids].tolist())
    print("INFO skin the clothes only hang beside: %d of %d triangles, %.2f%% of the cloth was nearest to it" % (tri_main.sum(), len(tris), 100 * touched), flush=True)


L.step("Reading the clothes")
before = set(bpy.data.objects)
cloth = L.one_mesh([o for o in L.import_file(clothes_path) if o.type == "MESH"], "Clothes")
for o in [o for o in bpy.data.objects if o not in before and o is not cloth]:
    bpy.data.objects.remove(o, do_unlink=True)
cloth.name = "Clothes%d" % (1 + max([int(o.name[7:] or 0) for o in bpy.data.objects if o.name.startswith("Clothes") and o is not cloth and o.name[7:].isdigit()], default=0))
e = P["matrix"]
page = Matrix([[e[c * 4 + r] for c in range(4)] for r in range(4)])
turn = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
placed = np.array(turn @ page @ turn.inverted())
C = L.coords(cloth) @ placed[:3, :3].T + placed[:3, 3]
if np.linalg.det(placed[:3, :3]) < 0:
    cloth.data.flip_normals()
cloth["kind"] = KIND
if KIND in ("shoe", "glove"):
    cloth["side"] = SIDE[1]


def own_bones():
    """The bones a piece of this kind may follow (None: every bone), and the one it follows when no other is near"""
    if KIND == "clothes":
        return None, None
    if KIND in ("hat", "glasses"):
        mine = [b == "head" for b in names]
    elif KIND == "hair":
        mine = [b == "head" or b.startswith(("neck_", "spine_", "clavicle_")) for b in names]
    elif KIND == "shoe":
        mine = [b.endswith(SIDE) and b.startswith(("thigh", "calf", "foot", "ball")) for b in names]
    else:
        mine = [b.endswith(SIDE) and b.startswith(("lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")) for b in names]
    main = {"shoe": "foot" + SIDE, "glove": "hand" + SIDE}.get(KIND, "head")
    return np.array(mine), names.index(main)


MINE, MAIN = own_bones()
if MINE is not None:
    # only the skin of its own part counts: a left shoe never lies on the right foot, a glove never on the hip
    corner_own = MINE[order[:, 0]][tris]
    ids = np.nonzero(corner_own.sum(1) >= 2)[0]
    if len(ids) < 20:
        L.fail("The skeleton has no %s for this piece. Find the skeleton again." % ("head" if MAIN == names.index("head") else "foot" if KIND == "shoe" else "hand"))
    tree = BVHTree.FromPolygons(Vp.tolist(), tris[ids].tolist())
    own_skin = np.unique(tris[ids])
if MODE == "pose":
    L.step("Reading the pose of the clothes")
    pick = C[::max(1, len(C) // 60000)]
    # every bone as a stick from its joint to the next one, with the body's own thickness round it
    NEXT = {"root": "pelvis", "pelvis": "spine_01", "spine_03": "neck_01", "spine_05": "neck_01", "hand_l": "middle_metacarpal_l", "hand_r": "middle_metacarpal_r"}
    child = {}
    for n in names:
        kids = [k for k in names if parent_of[k] == n and "twist" not in k]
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

def find_place():
    """The size and the small move that lay the clothes as close round the posed body as they can"""
    L.step("Finding the best size and place")
    pick = C[::max(1, len(C) // (2500 if KIND == "clothes" else 1000))]      # (a small piece needs fewer points to be judged)
    mid = (pick.min(0) + pick.max(0)) / 2

    def cost(a):
        pts = (pick - mid) * np.exp(a[0]) + mid + a[1:]
        signed = nearest(pts)[2]
        # skin through the cloth costs three times what loose cloth does; far-off cloth (a skirt, a tail) is capped.
        # Hair and hats are not drawn to the skin (big curls stand far off it): they are only lifted until no skin comes through
        return float(np.mean(np.where(signed < 0, 3 * np.minimum(-signed, 0.05 * height),
                                      LOOSE * np.minimum(np.abs(signed - GAP), 0.05 * height))))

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

    body_cx, most = float(np.median(Vp[:, 0])), 0.2
    every = C[::max(1, len(C) // 40000)]                # the piece in fine detail: a thin slice of it must not look torn
    if KIND == "shoe":
        # as long as the foot, under it, the heel at the heel
        F = Vp[own_skin][np.isin(order[own_skin, 0], [names.index(b) for b in ("foot" + SIDE, "ball" + SIDE) if b in names])]
        for _ in range(2):
            pts = (every - mid) * np.exp(a[0]) + mid + a[1:]
            long_p = np.percentile(pts[:, 1], 99) - np.percentile(pts[:, 1], 1)
            if len(F) < 20 or long_p < 1e-6:
                break
            a[0] += np.log(float(np.clip(1.1 * (F[:, 1].max() - F[:, 1].min()) / long_p, 0.4, 4.0)))      # (room for the toes)
            pts = (every - mid) * np.exp(a[0]) + mid + a[1:]
            a[1] += float((F[:, 0].min() + F[:, 0].max()) / 2 - (pts[:, 0].min() + pts[:, 0].max()) / 2)
            a[2] += float((F[:, 1].min() + F[:, 1].max()) / 2 - (pts[:, 1].min() + pts[:, 1].max()) / 2)
            a[3] += float(F[:, 2].min() - 0.004 * height - pts[:, 2].min())
    for _ in range(0 if TIGHT or KIND != "clothes" else 3):     # (for a tight fit the user has put it on already: only small steps from there)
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
    if (KIND == "clothes" and tall > 1.1 * height) or cost(a) > 1.5 * first or not 0.5 < np.exp(a[0]) < 2:
        most = 0.1                                         # (and then the size changes little: loose trousers stay long)
        a = np.zeros(4)                                    # the measure went wrong (one leg against a whole pair of trousers,
                                                           # for example): start from where the user put it
    best = cost(a)
    start, begin = float(a[0]), a.copy()
    if KIND != "clothes":
        most = 0.0                  # the size is measured (hair, shoes) or the user's: the search likes pieces that hug the skin,
                                    # so a shoe, a hat or hair would come out too small. It only moves them.
    for _ in range(7):
        moved = True
        while moved:
            moved = False
            for k in range(4):
                for way in (1, -1):
                    b = a.copy()
                    b[k] += way * stride[k]
                    if abs(b[0] - start) > most or np.abs(b[1:] - begin[1:]).max() > 0.12 * height:
                        continue
                    c = cost(b)
                    if c < best - 1e-9:
                        a, best, moved = b, c, True
        stride /= 2
    return a, mid, first, best


if MODE == "place":
    a, mid, first, best = find_place()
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


if TIGHT:                       # it need not be put on exactly: the small rest of the placing is done here
                                # (hair, hats, glasses and shoes stay exactly where the user put them: Auto place moves them)
    a, mid, first, best = find_place()
    if best < first:
        C = (C - mid) * np.exp(a[0]) + mid + a[1:]
L.set_coords(cloth, C)
ends = np.empty(len(cloth.data.edges) * 2, np.int64)
cloth.data.edges.foreach_get("vertices", ends)
if not RIGID and np.linalg.norm(C[ends[0::2]] - C[ends[1::2]], axis=1).max() > FINE:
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


cloth.data.calc_loop_triangles()
c_tris = np.empty(len(cloth.data.loop_triangles) * 3, np.int64)
cloth.data.loop_triangles.foreach_get("vertices", c_tris)
if KIND == "clothes":
    under_cloth(C, c_tris.reshape(-1, 3))


def tighten(C):
    """The piece takes the shape of the body. Every round looks how far the piece stands from the skin and takes that away,
    first over wide areas (so a piece that was put on a little wrong slides into its place), then over small ones. The move
    is blurred in space, so both sides of the cloth, its ribs and its seams go together and keep their shape. Each arm and
    each leg has a move of its own: where two of them nearly touch, one must not pull on the other."""
    rng = np.random.default_rng(1)
    sample = rng.permutation(len(C))[:150000]
    cell = 0.006 * height
    block = 0.012 * height
    part_of = np.array([(0 if not n.endswith(("_l", "_r")) or n.startswith("clavicle") else
                         (1 if n.startswith(("thigh", "calf", "foot", "ball")) else 3) + (n.endswith("_r"))) for n in names])
    for wide in (0.05, 0.035, 0.025, 0.018, 0.014, 0.012, 0.012, 0.012):
        low = C.min(0) - 0.03 * height
        size = tuple(np.ceil((C.max(0) + 0.03 * height - low) / cell).astype(int) + 2)
        cells = int(np.prod(size))

        def corners(points):
            p = (points - low) / cell
            i0 = np.floor(p).astype(np.int64)
            f = p - i0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        yield (np.ravel_multi_index((i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), size),
                               np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * np.abs(1 - dz - f[:, 2]))

        def blur(grid, s):
            for axis in range(3):
                apart = np.abs(np.arange(grid.shape[axis])[:, None] - np.arange(grid.shape[axis])[None])
                K = np.where(apart <= np.ceil(3 * s), np.exp(-0.5 * (apart / s) ** 2), 0.0)
                grid = np.moveaxis(np.tensordot(K, grid, (1, axis)), 0, axis)
            return grid

        Q = C[sample]
        loc, face, signed, far = nearest(Q)
        out = np.where((far < 1e-7)[:, None], face_n[face], np.where(signed >= 0, 1.0, -1.0)[:, None] * (Q - loc) / np.maximum(far, 1e-9)[:, None])
        # the side of the cloth that is seen is the one that has to lie even: the highest points round here
        at = np.floor((Q - low) / block + rng.random(3)).astype(np.int64)
        _, key = np.unique((at[:, 0] * 4096 + at[:, 1]) * 4096 + at[:, 2], return_inverse=True)
        rank = np.lexsort((signed, key))
        many = np.bincount(key)
        first_of = np.concatenate([[0], np.cumsum(many)[:-1]])
        top = signed[rank[first_of + ((many - 1) * 0.85).astype(int)]]
        under = signed[rank[first_of + ((many - 1) * 0.15).astype(int)]]
        thick = min(float(np.median((top - under)[many >= 8])) if (many >= 8).any() else 0.0, 0.006 * height)
        move = (GAP + thick - top[key])[:, None] * out
        # which arm or leg every point belongs to, from the skin under it
        share = np.zeros((len(Q), 5))
        corner = tris[face, 0]
        for k in range(order.shape[1]):
            np.add.at(share, (np.arange(len(Q)), part_of[order[corner, k]]), weight_of[corner, k])
        fields, shares = [], []
        ways = list(corners(Q))
        s = wide * height / cell / 2
        for part in range(5):
            w_part = share[:, part] + 0.02
            grids = []
            for c in range(4):
                g = np.zeros(cells)
                for flat, w in ways:
                    g += np.bincount(flat, weights=w * w_part * (move[:, c] if c < 3 else 1.0), minlength=cells)
                grids.append(blur(g.reshape(size), s).ravel())
            fields.append(np.stack([g / np.maximum(grids[3], 1e-12) for g in grids[:3]], 1))
            g = np.zeros(cells)
            for flat, w in ways:
                g += np.bincount(flat, weights=w * share[:, part], minlength=cells)
            shares.append(blur(g.reshape(size), 0.8).ravel())
        shares = np.stack(shares, 1)
        shares /= np.maximum(shares.sum(1, keepdims=True), 1e-12)
        field = [shares[:, part, None] * fields[part] for part in range(5)]
        whole = sum(field)
        done = np.empty_like(C)
        for a in range(0, len(C), 400000):
            got = np.zeros((len(C[a:a + 400000]), 3))
            for flat, w in corners(C[a:a + 400000]):
                got += w[:, None] * whole[flat]
            done[a:a + 400000] = C[a:a + 400000] + got
        C = done
        off = np.abs(top - GAP - thick) / height
        print("INFO tight %.3f: the cloth was %.4f from where it should lie (nine in ten under %.4f), thickness %.4f" % (wide, np.median(off), np.percentile(off, 90), thick / height), flush=True)
    return C


if TIGHT:
    L.step("Making the clothes tight")
    C = tighten(C)

L.step("Moving the clothes off the skin")
start = C.copy()
deep = 0
loc, face, signed, far = nearest(C) if not RIGID else (None, None, None, None)     # (a hard piece needs no skin under every point)
again = np.empty(0, np.int64)
for turn_no in range(0 if RIGID else 3):         # (a hat or glasses stay one hard piece: Fit has put them where nothing comes through)
    if len(again):                          # only what moved has to be measured again
        loc[again], face[again], signed[again], far[again] = nearest(C[again])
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
    again = np.nonzero(np.linalg.norm(move, axis=1) > 1e-9)[0]
    C += move
    total = C - start
    size = np.linalg.norm(total, axis=1)
    over = size > CAP
    C[over] = start[over] + total[over] * (CAP / size[over])[:, None]
moved = np.linalg.norm(C - start, axis=1)

L.step("Giving the clothes the body's bones")


def weights():
    """Every clothes point takes the bone weights of the skin under it (only its own part's bones for hair, shoes and
    gloves). Gives the four strongest bones of every point, and how much each counts"""
    if RIGID:                                       # a hat or glasses: the head alone
        return np.full((count, 4), MAIN, np.int64), np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    if len(again):
        loc[again], face[again], signed[again], far[again] = nearest(C[again])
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
    cols = np.arange(len(names)) if MINE is None else np.nonzero(MINE)[0]          # (only the bones it may have: less to carry)
    dense = np.zeros((len(V), len(names)), np.float32)
    np.put_along_axis(dense, order, top.astype(np.float32), 1)
    dense = dense[:, cols]
    W = np.zeros((count, len(cols)), np.float32)
    for k in range(3):
        W += bary[:, k, None].astype(np.float32) * dense[tri[:, k]]
    del dense
    if MINE is not None:
        main = int(np.nonzero(cols == MAIN)[0][0])
        if KIND == "hair":                          # all of the hair above the base of the skull goes with the head alone
            k = np.clip((C[:, 2] - world["head"][2, 3]) / (0.03 * height) + 1, 0, 1).astype(np.float32)
            W *= (1 - k)[:, None]
            W[:, main] += k
        W[W.sum(1) < 1e-6, main] = 1
    W = spread(W, 6)
    pick = np.argsort(-W, axis=1)[:, :4]
    strength = np.take_along_axis(W, pick, 1).astype(np.float64)
    if pick.shape[1] < 4:                           # (a piece with fewer than four bones of its own)
        pick = np.pad(pick, ((0, 0), (0, 4 - pick.shape[1])), mode="edge")
        strength = np.pad(strength, ((0, 0), (0, 4 - strength.shape[1])))
    strength /= np.maximum(strength.sum(1, keepdims=True), 1e-12)
    return cols[pick], strength


c_order, c_top = weights()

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

import layers
if len(layers.pieces()) > 1:
    L.step("Putting it under the other clothes" if P.get("under") else "Putting it over the other clothes")
if KIND == "glove" or (KIND == "shoe" and not P.get("under")):
    cloth["stay_top"] = True                        # clothes put on later still go under it
layers.wear(cloth, str(P.get("title", "")), bool(P.get("under")), body)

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
                              "deep": deep, "list": layers.listed(), "pieces": len([o for o in bpy.data.objects if o.name.startswith("Clothes")])}),
      flush=True)
