# Moonlit Studio: expressions. Google's GNM head (Apache 2.0, https://github.com/google/GNM) is shaped to the character's
# own face, then its expressions are carried over to every point of the character near the face.
# For a mouth that opens, the lips are cut apart along the line between them and get an inside: the skin behind the
# lips, gums, teeth and a tongue ("Mouth"), also shaped after Google's head.
#   build()  works everything out for a character, save() keeps it (a plain file of numbers)
#   add()    puts it on the character: cuts the lips, adds the mouth and the shapes
import heapq
import json
import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import blinklib as B
import studio_lib as L
import teeth

HERE = os.path.dirname(os.path.abspath(__file__))
CLOSED = ("Smile", "Sad", "Angry", "Wink_L", "Wink_R")         # in these the lips stay together
OPEN = ("Jaw", "Tongue", "BigSmileLips", "SurprisedLips")      # the pieces that part the lips
# How the expressions are mixed from the pieces in gnm_face.npz, sorted by the part of the face: every part can be made
# weaker or stronger, on each side by itself ("mix": {expression: {part: [left, right]}}, 1 = as Google's head does it)
RECIPE = {
    "Smile": {"cheeks": {"CheekRaise": .65}, "mouth": {"SmileLips": 1}},
    "BigSmile": {"cheeks": {"CheekRaise": .65}, "mouth": {"BigSmileLips": 1}, "jaw": {"Jaw": .42}},
    "Sad": {"brows": {"BrowInner": 1, "BrowLower": .35}, "mouth": {"SadLips": 1}},
    "Angry": {"brows": {"BrowLower": 1}, "eyes": {"LidTight": .6, "LidRaise": .3}, "cheeks": {"NoseWrinkle": .45}, "mouth": {"AngryLips": 1}},
    "Surprised": {"brows": {"BrowInner": 1, "BrowOuter": 1}, "eyes": {"LidRaise": .7}, "mouth": {"SurprisedLips": 1}, "jaw": {"Jaw": .5}},
    "MouthOpen": {"jaw": {"Jaw": .9}},
    "TongueOut": {"jaw": {"Jaw": .65}, "tongue": {"Tongue": 1}},
    "Wink_L": {"brows": {"BrowLower": .3}, "cheeks": {"CheekRaise": .8}, "mouth": {"SmileLips": .63}},
    "Wink_R": {"brows": {"BrowLower": .3}, "cheeks": {"CheekRaise": .8}, "mouth": {"SmileLips": .63}},
}
EYE_MARKS = {"R": (39, 38, 37, 36, 41, 40), "L": (42, 43, 44, 45, 46, 47)}      # inner, upper x 2, outer, lower x 2
# more places of the face that can be put right by hand (68 and 69: the cheeks, see google())
SPOTS = {"brow_in_R": 21, "brow_mid_R": 19, "brow_out_R": 17, "brow_in_L": 22, "brow_mid_L": 24, "brow_out_L": 26, "nose": 30, "nose_R": 31, "nose_L": 35,
         "cheek_R": 68, "cheek_L": 69, "jaw_R": 4, "jaw_L": 12, "chin": 8}
MOUTH_MARKS = {"right": (48, 60), "left": (54, 64), "top": (51,), "bottom": (57,), "middle": (62, 66)}


def google():
    d = dict(np.load(os.path.join(HERE, "gnm_face.npz")))
    for k in ("identity", "mouth_identity"):
        d[k] = d[k].astype(np.float64) / 1e4
    for k in d:
        if d[k].dtype == np.float32:
            d[k] = d[k].astype(np.float64)
    d["names"] = [str(x) for x in d["names"]]
    m, T = marks(d, d["points"]), d["points"]               # the cheeks: below the outer half of each eye, as high as the nose
    ahead = np.where(d["mask"] & (normals(T, d["quads"])[:, 1] < -.2))[0]
    for eye, side in (((36, 37, 41), 31), ((45, 44, 46), 35)):
        at = np.array([m[list(eye), 0].mean(), m[side, 2] + .25 * (m[eye[0], 2] - m[side, 2])])
        i = ahead[np.argmin(np.linalg.norm(T[ahead][:, [0, 2]] - at, axis=1))]
        d["marks"], d["mark_weights"] = np.r_[d["marks"], [[i, i, i]]], np.r_[d["mark_weights"], [[1., 0., 0.]]]
    return d


def marks(d, X):
    """The 68 known places of a face (eye corners, lips and so on) on Google's head"""
    return (X[..., d["marks"], :] * d["mark_weights"][:, :, None]).sum(-2)


def similar(A, Bp, w):
    """The turn, size and place that brings A closest to B"""
    w = w / w.sum()
    ca, cb = w @ A, w @ Bp
    a, b = A - ca, Bp - cb
    U, S, Vt = np.linalg.svd((b * w[:, None]).T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (w @ (a * a).sum(1))
    return s, R, cb - s * R @ ca


def eye_targets(eyes):
    out, ids = [], []
    for side in "RL":
        e = eyes[side]
        up, lo = (np.array([e["inner"]] + e[k] + [e["outer"]]) for k in ("upper", "lower"))
        at = lambda P, s: [np.interp(s, [0, .25, .5, .75, 1], P[:, k]) for k in range(3)]
        out += [at(up, 0), at(up, .34), at(up, .66), at(up, 1), at(lo, .66), at(lo, .34)]
        ids += EYE_MARKS[side]
    return np.array(out), np.array(ids)


def thin_plate(C, D, smooth=1e-6):
    """A smooth bend that moves the points C by D; gives a function for any points"""
    size = np.ptp(C, axis=0).max()
    n, c = len(C), C.mean(0)
    X = (C - c) / size
    K = np.linalg.norm(X[:, None] - X[None], axis=2)
    P = np.c_[np.ones(n), X]
    M = np.block([[K - smooth * np.eye(n), P], [P.T, np.zeros((4, 4))]])
    W = np.linalg.solve(M, np.r_[D, np.zeros((4, 3))])

    def bend(Q):
        Y = (Q - c) / size
        return np.concatenate([np.linalg.norm(y[:, None] - X[None], axis=2) @ W[:n] for y in np.array_split(Y, len(Y) // 4000 + 1)]) + np.c_[np.ones(len(Y)), Y] @ W[n:]
    return bend


def _tree(P):
    t = KDTree(len(P))
    for i, p in enumerate(P.tolist()):
        t.insert(p, i)
    t.balance()
    return lambda Q: (lambda r: (np.array([x[1] for x in r]), np.array([x[2] for x in r])))([t.find(q) for q in Q.tolist()])


def normals(P, quads):
    f = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
    n = np.stack([sum(np.bincount(quads[:, k], f[:, a], len(P)) for k in range(4)) for a in range(3)], 1)
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)


def front(obj, x, z, y, many):
    """A part of the model seen straight from the front: how deep every spot lies and its painted colour"""
    V, _ = B._world(obj)
    tri, loops, mat = L.triangle_facts(obj.data)
    keep = np.ones(len(tri), bool)              # every triangle that reaches into the window: a big one at its rim left a hole there
    for axis, (lo, hi) in ((0, x), (2, z), (1, y)):
        W = V[:, axis][tri[keep]]
        keep[keep] = (W.max(1) > lo) & (W.min(1) < hi)
    tri, loops, mat = tri[keep], loops[keep], mat[keep]
    if len(tri) < 20:
        return None
    used, flat = np.unique(tri, return_inverse=True)
    tree = BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())
    nz, nx = int(many * (z[1] - z[0]) / (x[1] - x[0])), many
    xs, zs = x[0] + (np.arange(nx) + .5) / nx * (x[1] - x[0]), z[1] - (np.arange(nz) + .5) / nz * (z[1] - z[0])
    hit, at = np.full(nz * nx, -1), np.zeros((nz * nx, 3))
    ahead = Vector((0, 1, 0))
    for i, (b, a) in enumerate((b, a) for b in zs.tolist() for a in xs.tolist()):
        p, _, t, _ = tree.ray_cast(Vector((a, y[0], b)), ahead)
        if p is not None:
            hit[i], at[i] = t, p
    ok = hit >= 0
    t = hit[ok]
    share = inner(V[tri[t]], at[ok])
    me = obj.data
    uv = L.whole(me, me.uv_layers[0].name, np.float32, 2)
    spot = (uv[loops[t]] * share[..., None]).sum(1) % 1.0
    got = np.full((len(t), 3), .5)
    for m in np.unique(mat[t]):
        node = L.base_node(me.materials[m])
        if node is not None and node.image.size[0]:
            px = L.pixels(node.image)
            h, w = px.shape[:2]
            s = mat[t] == m
            got[s] = px[np.clip((spot[s, 1] * h).astype(int), 0, h - 1), np.clip((spot[s, 0] * w).astype(int), 0, w - 1), :3]
    colour, deep = np.full((nz * nx, 3), np.nan), np.full(nz * nx, np.nan)
    colour[ok], deep[ok] = got, at[ok, 1]
    return xs, zs, colour.reshape(nz, nx, 3), deep.reshape(nz, nx)


def inner(T, P):
    """Where in these triangles (n x 3 corners x 3) the points lie: the share of every corner"""
    v0, v1, v2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], P - T[:, 0]
    d00, d01, d11, d20, d21 = ((a * b).sum(1) for a, b in ((v0, v0), (v0, v1), (v1, v1), (v2, v0), (v2, v1)))
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    b1, b2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    share = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    return share / share.sum(1, keepdims=True)


def soft(a, r):
    """A soft blur over r cells (across and down); empty cells are left out"""
    k = np.exp(-.5 * (np.arange(-3 * r, 3 * r + 1) / r) ** 2)
    full = np.where(np.isfinite(a), a, 0.0), np.isfinite(a) * 1.0
    out = []
    for b in full:
        for ax in (0, 1):
            b = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 3 * r, mode="edge"), k, "valid"), ax, b)
        out.append(b)
    return out[0] / np.maximum(out[1], 1e-9)


def find_mouth(obj, guess, wide):
    """The exact mouth near the guessed one, from the colour of the lips and the dark line between them: both corners,
    the middle of that line and the edges of the two lips above and below it. None when the lips have no colour."""
    G = {k: np.array(v) for k, v in guess.items()}
    mid, half = G["middle"], (G["left"][0] - G["right"][0]) / 2
    box_x, box_z = (mid[0] - 1.7 * half, mid[0] + 1.7 * half), (mid[2] - .55 * wide, mid[2] + .42 * wide)
    seen = front(obj, box_x, box_z, (mid[1] - .6 * wide, mid[1] + 1.2 * wide), 260)
    if seen is None:
        return None
    xs, zs, C, D = seen
    cell = xs[1] - xs[0]
    r = max(1, round(.018 * wide / cell))
    lum = soft(C @ [.3, .59, .11], r)
    red = soft((C[..., 0] - C[..., 1]) / (C.sum(2) + .05) + .5 * (C[..., 2] - C[..., 1]) / (C.sum(2) + .05), r)     # lips: less green
    X, Z = np.meshgrid((xs - mid[0]) / half, (zs - mid[2]) / wide)
    lips = (np.abs(X) < .45) & (np.abs(Z) < .13)
    skin = ((np.abs(X) > 1.25) | (Z < -.42) | (Z > .33)) & np.isfinite(D)
    a, b = np.median(red[lips]), np.median(red[skin])
    spread = np.percentile(np.abs(red[skin] - b), 80)
    print("MOUTH lips %.3f skin %.3f spread %.3f" % (a, b, spread), flush=True)
    if a - b < max(.012, 1.2 * spread):
        return None
    mask = (red > b + .45 * (a - b)) & (np.abs(Z) < .4)
    blob = lips & mask
    for _ in range(400):                        # everything that hangs together with the middle of the lips
        more = blob.copy()
        more[1:] |= blob[:-1]; more[:-1] |= blob[1:]; more[:, 1:] |= blob[:, :-1]; more[:, :-1] |= blob[:, 1:]
        more &= mask
        if (more == blob).all():
            break
        blob = more
    tall = blob.sum(0) * cell
    cols = np.where(tall > .035 * wide)[0]
    if len(cols) < 10:
        return None
    # the line between the lips: the darkest way from left to right
    top, low = np.full(len(xs), np.nan), np.full(len(xs), np.nan)
    for c in cols:
        rows = np.where(blob[:, c])[0]
        top[c], low[c] = zs[rows[0]], zs[rows[-1]]
    cost = lum / np.nanmedian(lum[blob]) + .6 * np.abs(Z) / .13 * .25
    c0, c1 = cols[0], cols[-1]
    cost[~blob] += .6
    way = [cost[:, c0]]
    step = []
    for c in range(c0 + 1, c1 + 1):
        p = way[-1]
        three = np.stack([np.r_[9e9, p[:-1]], p, np.r_[p[1:], 9e9]])
        k = three.argmin(0)
        step.append(k - 1)
        way.append(cost[:, c] + three[k, np.arange(len(p))] + .02 * np.abs(k - 1))
    row = [int(way[-1].argmin())]
    for k in step[::-1]:
        row.append(row[-1] + int(k[row[-1]]))
    row = np.array(row[::-1])
    dd = np.where(np.isfinite(D), D, np.nanmax(D))

    def spot(r_, c):
        return [float(xs[c]), float(dd[r_, c]), float(zs[r_])]
    m = int(round((c0 + c1) / 2))
    near = [c for c in cols if abs(c - m) < .12 * (c1 - c0)]
    rt, rl = (int(np.abs(zs - np.median(v[near])).argmin()) for v in (top, low))
    out = {"right": spot(row[0], c0), "left": spot(row[-1], c1), "top": spot(rt, m), "bottom": spot(rl, m), "middle": spot(row[m - c0], m)}
    if not (.6 < (out["left"][0] - out["right"][0]) / (2 * half) < 1.6 and out["top"][2] > out["middle"][2] > out["bottom"][2]):
        return None
    return out


def skin_like(obj, ids, mid, wide):
    """Which of these points have the colour of the skin of the cheeks and the nose (so no hair)"""
    me = obj.data
    if not me.uv_layers:
        return np.ones(len(ids), bool)
    corner = np.full(len(me.vertices), -1)
    v = L.whole(me, ".corner_vert", np.int32)
    corner[v] = np.arange(len(v))
    face = np.full(len(v), 0, np.int32)
    tri, loops, mat = L.triangle_facts(me)
    face[loops.ravel()] = np.repeat(mat, 3)
    c = corner[ids]
    uv, m = L.whole(me, me.uv_layers[0].name, np.float32, 2)[c] % 1.0, face[c]
    got = np.full((len(ids), 3), .5)
    for k in np.unique(m):
        node = L.base_node(me.materials[k])
        if node is not None and node.image.size[0]:
            px = L.pixels(node.image)
            h, w = px.shape[:2]
            s = m == k
            got[s] = px[np.clip((uv[s, 1] * h).astype(int), 0, h - 1), np.clip((uv[s, 0] * w).astype(int), 0, w - 1), :3]
    P = B._world(obj)[0][ids]
    nose = (np.abs(P[:, 0] - mid[0]) < .8 * wide) & (P[:, 2] < mid[2] - .4 * wide) & (P[:, 2] > mid[2] - 1.3 * wide)
    if nose.sum() < 30:
        return np.ones(len(ids), bool)
    light = got @ [.3, .59, .11]
    tint = got / (got.sum(1)[:, None] + .02)
    a, b = np.median(light[nose]), np.median(tint[nose], 0)
    return (light > .5 * a) & (np.abs(tint - b).max(1) < .11)


def fit(obj, eyes, mouth=None, line=None, pins=None):
    """Google's head in the shape of this face. eyes: the eye outlines, mouth: five points or None (then only the eyes
    lead), line: the line between the lips, pins: places of the face set by hand (some of SPOTS). Returns the fitted points and the function that brings any point of
    Google's head onto this one."""
    d = google()
    V, M = B._world(obj)
    me = obj.data
    N = np.empty(len(V) * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    N = N.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    target, ids = eye_targets(eyes)
    wide = np.mean([np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values()])
    mids = [[i] for i in ids]
    if mouth:
        target = np.r_[target, [mouth[k] for k in MOUTH_MARKS]]
        mids += [list(MOUTH_MARKS[k]) for k in MOUTH_MARKS]
    if pins:
        target = np.r_[target, [pins[k] for k in pins]]
        mids += [[SPOTS[k]] for k in pins]
    Tm, Im = marks(d, d["points"]), marks(d, d["identity"])
    Tl = np.array([Tm[i].mean(0) for i in mids])
    Il = np.stack([Im[:, i].mean(1) for i in mids], 1)
    T, I, quads = d["points"], d["identity"], d["quads"]
    mid = target[:12].mean(0)
    near = np.where((np.abs(V[:, 0] - mid[0]) < 4 * wide) & (V[:, 2] - mid[2] < 3 * wide) & (V[:, 2] - mid[2] > -5 * wide)
                    & (V[:, 1] < mid[1] + 3 * wide) & (N[:, 1] < .3))[0]
    near = near[::max(1, len(near) // 120000)]
    near = near[skin_like(obj, near, mid, wide)]
    P, NP = V[near], N[near]
    closest = _tree(P)
    mi = np.where(d["mask"])[0]
    c = np.zeros(len(I))
    s, R, t = similar(Tl, target, np.ones(len(Tl)))
    for it in range(32):
        X, Xl = T + np.tensordot(c, I, 1), Tl + np.tensordot(c, Il, 1)
        W = s * X @ R.T + t
        j, dist = closest(W[mi])
        ok = (dist < wide * (1.2 if it < 8 else .5 if it < 18 else .25)) & ((normals(W, quads)[mi] * NP[j]).sum(1) > .5)
        A, To = mi[ok], P[j[ok]]
        wl = len(A) / 12
        s, R, t = similar(np.r_[X[A], Xl], np.r_[To, target], np.r_[np.ones(len(A)), np.full(len(Xl), wl)])
        if it >= 5:
            q = A[::3]
            back = lambda Z: (Z - t) @ R / s
            G = np.r_[I[:, q].reshape(len(I), -1).T, np.sqrt(wl / 3) * Il.reshape(len(I), -1).T]
            y = np.r_[(back(To[::3]) - T[q]).ravel(), np.sqrt(wl / 3) * (back(target) - Tl).ravel()]
            c = np.linalg.solve(G.T @ G + len(q) * .0015 ** 2 * np.eye(len(I)), G.T @ y)
    X, Xl = T + np.tensordot(c, I, 1), Tl + np.tensordot(c, Il, 1)
    place = lambda Z: s * Z @ R.T + t
    if pins:                                    # a face unlike a human one: first a wide, soft bend onto all known places
        first, known = place, place(Xl)
        wide_bend = thin_plate(known, target - known, 1e-4)
        place = lambda Z: (lambda p: p + wide_bend(p))(first(Z))
    W = place(X)
    j, dist = closest(W[mi])
    off = np.percentile(dist, [50, 90]) / wide
    # the last step: bent exactly onto the eyes, the mouth and the skin
    rest = mi[(dist < .12 * wide) & ((normals(W, quads)[mi] * NP[j]).sum(1) > .7)][::2]
    rest = rest[np.linalg.norm(W[rest][:, None] - place(Xl)[None], axis=2).min(1) > .3 * wide]
    C, To = np.r_[place(Xl), W[rest]], np.r_[target, P[closest(W[rest])[0]]]
    if line is not None:                        # two more points on the line between the lips, beside its middle
        m = place(marks(d, X))
        ends = [m[list(MOUTH_MARKS[k])].mean(0)[0] for k in ("right", "left")]
        for pair in ((61, 67), (63, 65)):
            p = m[list(pair)].mean(0)
            x = line[0, 0] + (p[0] - ends[0]) / (ends[1] - ends[0]) * (line[-1, 0] - line[0, 0])
            C, To = np.r_[C, [p]], np.r_[To, [[np.interp(x, line[:, 0], line[:, k]) for k in range(3)]]]
    bend = thin_plate(C, To - C, 1e-4)
    to = lambda Z: (lambda p: p + bend(p))(place(Z))
    print("FACE fit: size %.3f, largest shape number %.2f, off by %.3f / %.3f of an eye's width" % (s, np.abs(c).max(), *off), flush=True)
    return {"data": d, "X": X, "to": to, "place": place, "turn": lambda Z: s * Z @ R.T, "shape": c, "wide": wide, "mid": mid}


def smoother(points, quads, levels=2):
    """The same surface with finer, rounded faces"""
    me = bpy.data.meshes.new("GNM")
    me.from_pydata(points.tolist(), [], quads.tolist())
    ob = bpy.data.objects.new("GNM", me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("s", "SUBSURF")
    m.levels = m.render_levels = levels
    m.boundary_smooth = "ALL"
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    fine = ev.to_mesh()
    P = np.empty(len(fine.vertices) * 3)
    fine.vertices.foreach_get("co", P)
    Q = np.empty(len(fine.loops), np.int64)
    fine.loops.foreach_get("vertex_index", Q)
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    return P.reshape(-1, 3), Q.reshape(-1, 4)


def lip_line(obj, mouth, wide):
    """The line between the lips from the right corner to the left one (65 points): the darkest and deepest way
    between them, close to the bow through the corners and the middle"""
    A, M, Z = (np.array(mouth[k]) for k in ("right", "middle", "left"))
    long = Z[0] - A[0]
    seen = front(obj, (A[0] - .05 * long, Z[0] + .05 * long), (min(A[2], M[2], Z[2]) - .3 * wide, max(A[2], M[2], Z[2]) + .3 * wide),
                 (M[1] - .8 * wide, M[1] + 1.2 * wide), 360)
    if seen is None:
        return None
    xs, zs, C, D = seen
    cell = xs[1] - xs[0]
    lum = C @ [.3, .59, .11]
    few, many = max(1, round(.008 * wide / cell)), max(2, round(.05 * wide / cell))
    deep = np.where(np.isfinite(D), D, np.nanmax(D))
    dark = soft(lum, few) / np.maximum(soft(lum, many), 1e-3)           # below 1: darker than what lies round it
    crease = (soft(deep, few) - soft(deep, many)) / wide                # above 0: deeper than what lies round it
    bow = np.polyfit([A[0], M[0], Z[0]], [A[2], M[2], Z[2]], 2)
    off = (zs[:, None] - np.polyval(bow, xs)[None]) / wide
    ends = np.minimum(np.abs(xs - A[0]), np.abs(xs - Z[0])) / long      # the corners are known: near them it stays closer
    cost = dark - 12 * crease + (off / np.clip(.03 + .5 * ends, .03, .10)) ** 2 * .25
    way, step = [cost[:, 0]], []
    for c in range(1, len(xs)):
        p = way[-1]
        three = np.stack([np.r_[9e9, p[:-1]], p, np.r_[p[1:], 9e9]])
        three[[0, 2]] += .04
        k = three.argmin(0)
        step.append(k - 1)
        way.append(cost[:, c] + three[k, np.arange(len(p))])
    row = [int(way[-1].argmin())]
    for k in step[::-1]:
        row.append(row[-1] + int(k[row[-1]]))
    row = np.array(row[::-1])
    z = np.convolve(np.pad(zs[row], 3 * few, mode="edge"), np.ones(6 * few + 1) / (6 * few + 1), "valid")
    y = soft(deep, few)[np.clip(((zs[0] - z) / cell).round().astype(int), 0, len(zs) - 1), np.arange(len(xs))]
    x = np.linspace(A[0] + .012 * long, Z[0] - .012 * long, 65)
    return np.stack([x, np.interp(x, xs, y), np.interp(x, xs, z)], 1)


def sides(V, line, wide):
    """Above (1) or below (-1) the line between the lips, for the points on and round the lips; 0 everywhere else"""
    z = np.interp(V[:, 0], line[:, 0], line[:, 2])
    y = np.interp(V[:, 0], line[:, 0], line[:, 1])
    near = (V[:, 0] > line[0, 0]) & (V[:, 0] < line[-1, 0]) & (np.abs(V[:, 2] - z) < .7 * wide) & (np.abs(V[:, 1] - y) < .9 * wide)
    return np.where(near, np.where(V[:, 2] >= z, 1, -1), 0).astype(np.int8)


def lips_of(P, quads, top, low, wide):
    """Which lip of Google's face each of its points belongs to (1 upper, -1 lower, 0 neither): the edge of the lip
    that is nearer when you walk along the skin. Height alone cannot tell, the lips lie on each other."""
    E = np.unique(np.sort(np.r_[quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]], 1), axis=0)
    ends = P[[top[0], top[-1]]]
    near = np.linalg.norm(P - P[np.r_[top, low]].mean(0), axis=1) < np.linalg.norm(ends[1] - ends[0]) / 2 + wide
    E = E[near[E].all(1)]
    size = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    beside = {}
    for (a, b), l in zip(E.tolist(), size.tolist()):
        beside.setdefault(a, []).append((b, l))
        beside.setdefault(b, []).append((a, l))
    far = []
    for seeds in (top[1:-1], low[1:-1]):
        done, heap = {}, [(0., int(i)) for i in seeds]
        while heap:
            l, i = heapq.heappop(heap)
            if i in done or l > .8 * wide:
                continue
            done[i] = l
            for j, more in beside.get(i, ()):
                if j not in done:
                    heapq.heappush(heap, (l + more, j))
        d = np.full(len(P), np.inf)
        d[list(done)] = list(done.values())
        far.append(d)
    within = (P[:, 0] > ends[0][0]) & (P[:, 0] < ends[1][0]) & (np.minimum(*far) < .7 * wide)
    return np.where(within, np.where(far[0] <= far[1], 1, -1), 0).astype(np.int8)


def build(obj, eyes, mouth, pins=None):
    """Everything needed to give the expressions to any points of this character"""
    wide = float(np.mean([np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values()]))
    line = lip_line(obj, mouth, wide)
    f = fit(obj, eyes, mouth, line, pins)
    d, X, to = f["data"], f["X"], f["to"]
    rest, quads = smoother(to(X), d["quads"])
    face = {"names": np.array(d["names"]), "points": rest, "quads": quads, "wide": f["wide"],
            "corners": np.array([np.mean([to(marks(d, X)[None, i])[0] for i in v], 0) for v in ((48, 60), (61, 67), (62, 66), (63, 65), (54, 64))])}
    m = to(marks(d, X))
    face["spots"] = np.array([pins[k] if pins and k in pins else m[i] for k, i in SPOTS.items()])
    face["middle"] = float(f["mid"][0])
    for k in d["names"]:
        face["shape_" + k] = smoother(to(X + d["face_" + k]), d["quads"])[0] - rest
    if line is not None:
        face["line"] = line
        face["lips"] = lips_of(rest, quads, d["face_ring_top"], d["face_ring_low"], f["wide"])
        inside(face, f)
        jaw = face["mouth_Jaw"]
        clear_mouth(obj, face)                  # (a pocket between the lips is not the skin the teeth have to stay behind)
        skin = tuck(obj, face)
        face["lip_colour"] = np.array(lip_colour(obj, face), float)
        face["teeth"] = np.array(json.dumps(teeth_data(face, d, jaw, skin), separators=(",", ":")))
    return face


def inside(face, f):
    """The inside of the mouth: a skin from the cut lips back to Google's mouth, its gums, teeth and tongue"""
    d, to, line, wide, names = f["data"], f["to"], face["line"], f["wide"], f["data"]["names"]
    M = d["mouth_points"] + np.tensordot(f["shape"], d["mouth_identity"], 1)
    quads, kind = d["mouth_quads"], d["mouth_kind"]
    top, low = d["ring_top"], d["ring_low"]
    # teeth and tongue keep their own form: they are only turned, sized and put behind the lips
    ring = np.r_[top, low[1:-1]]
    lips = marks(d, f["X"])[48:68]
    A, Bp = np.r_[M[ring], lips], np.r_[to(M[ring]), to(lips)]
    s, R, t = similar(A, Bp, np.ones(len(A)))
    hard = lambda Z: s * Z @ R.T + t
    skin = np.unique(quads[kind == 0])
    back = np.clip((hard(M)[:, 1] - hard(M[ring])[:, 1].mean()) / (.5 * wide), 0, 1)[:, None]        # the throat keeps its form too
    both = lambda Z: to(Z) * (1 - back) + hard(Z) * back
    rest = hard(M)
    rest[skin] = both(M)[skin]
    move = {}
    for k in names:
        m = d["mouth_" + k] @ R.T * s
        m[skin] = (both(M + d["mouth_" + k]) - both(M))[skin]
        move[k] = m
    # the lips are as thick as they are: no tooth may stand in front of the skin that covers it
    hidden = np.unique(quads[kind == 2])
    front_ = np.interp(rest[hidden][:, 0], line[:, 0], line[:, 1]) + .05 * wide
    within = (rest[hidden][:, 0] > line[0, 0]) & (rest[hidden][:, 0] < line[-1, 0])
    push = max(0.0, float((front_ - rest[hidden][:, 1])[within].max())) if within.any() else 0.0
    print("MOUTH size %.3f, pushed back %.3f of an eye's width" % (s, push / wide), flush=True)
    rest[np.unique(quads[kind > 0]), 1] += push
    # from the edge of the cut lips to Google's ring: three rows
    P, F, K = [rest], [quads], [kind]
    shape = {k: [v] for k, v in move.items()}
    count = len(rest)
    for way, sign in ((top, 1), (low, -1)):
        x = rest[way][:, 0]
        share = (x - x[0]) / (x[-1] - x[0])
        share = np.maximum.accumulate(share)
        x = line[0, 0] + share * (line[-1, 0] - line[0, 0])
        edge = np.stack([x, np.interp(x, line[:, 0], line[:, 1]), np.interp(x, line[:, 0], line[:, 2])], 1)
        edge[1:-1] += np.array([0, .012, sign * .006]) * wide                 # its first row hides behind the lip
        ids, go = moves(face, edge, np.full(len(edge), sign, np.int8), cut=False)
        first = {k: np.zeros_like(edge) for k in names}
        for k in names:
            first[k][ids] = go[k]
        rows = [np.arange(len(way)) + count, np.arange(len(way)) + count + len(way), way]
        mid = (edge + rest[way]) / 2 + np.array([0, 0, sign * .012 * wide])
        mid[[0, -1]] = (edge + rest[way])[[0, -1]] / 2
        P += [edge, mid]
        for k in names:
            shape[k] += [first[k], (first[k] + move[k][way]) / 2]
        for a, b in zip(rows, rows[1:]):
            q = np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)
            F.append(q if sign > 0 else q[:, ::-1])
            K.append(np.zeros(len(q), np.int8))
        count += 2 * len(way)
    P, F, K = np.concatenate(P), np.concatenate(F), np.concatenate(K)
    fine, Q = smoother(P, F, 1)
    face["mouth_points"], face["mouth_quads"] = fine, Q
    face["mouth_kind"] = np.repeat(K, 4)
    for k in names:
        face["mouth_" + k] = smoother(P + np.concatenate(shape[k]), F, 1)[0] - fine


def tuck(obj, face):
    """No tooth, gum or skin of the mouth may come out through the face: on a short chin the lower half of the mouth
    becomes shorter, and what still stands in front of the skin goes behind it, at rest and in every movement"""
    P, line, wide = face["mouth_points"], face["line"], float(face["wide"])
    V, _ = B._world(obj)
    lo, hi = P.min(0) - 1.5 * wide, P.max(0) + 1.5 * wide
    tri = L.triangles(obj)
    tri = tri[((V > lo) & (V < hi)).all(1)[tri].all(1)]
    used, flat = np.unique(tri, return_inverse=True)
    skin = BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())
    z = np.interp(P[:, 0], line[:, 0], line[:, 2])
    under = np.where((P[:, 2] < z - .15 * wide) & (P[:, 1] < line[:, 1].min() + 1.6 * wide))[0]
    room = []
    for i in under.tolist():
        hit = skin.ray_cast(Vector((P[i, 0], P[i, 1], z[i] - .1 * wide)), Vector((0, 0, -1)))[0]
        if hit is not None:
            room.append((z[i] - hit.z - .06 * wide) / (z[i] - P[i, 2]))
    short = float(np.clip(np.percentile(room, 2), .35, 1)) if room else 1.
    P = P.copy()
    low = P[:, 2] < z
    P[low, 2] = z[low] + (P[low, 2] - z[low]) * short
    past = np.maximum(np.maximum(line[0, 0] - P[:, 0], P[:, 0] - line[-1, 0]), 0)
    away = np.hypot(np.hypot(P[:, 2] - z, past), np.maximum(P[:, 1] - np.interp(P[:, 0], line[:, 0], line[:, 1]), 0)) / wide
    gap = .05 * wide * B._smooth(away / .12)                # (the edge itself is the lip)
    ahead, most = Vector((0, 1, 0)), line[:, 1].min() + 1.3 * wide

    def behind(tree, Q):
        out = np.zeros(len(Q))
        for i in np.where(away > .02)[0].tolist():
            hit = tree.ray_cast(Vector((Q[i, 0], lo[1] - wide, Q[i, 2])), ahead)[0]
            if hit is not None and hit.y < most:
                out[i] = max(0., hit.y + gap[i] - Q[i, 1])
        return out
    first = behind(skin, P)
    P[:, 1] += first
    quads, worst = face["quads"], 0.
    tri = np.r_[quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]].tolist()
    still = behind(BVHTree.FromPolygons(face["points"].tolist(), tri), P)      # (only what a movement adds)
    for k in (str(k) for k in face["names"] if k != "Tongue"):          # (the tongue comes out between the lips)
        face["mouth_" + k] = move = face["mouth_" + k].copy()
        push = np.zeros(len(P))
        for much in (1, 2):                                 # (the sliders go up to twice the movement)
            there = behind(BVHTree.FromPolygons((face["points"] + much * face["shape_" + k]).tolist(), tri), P + much * move)
            push = np.maximum(push, (there - still) / much + (there > still) * gap * (much - 1) / much)
        move[:, 1] += push
        worst = max(worst, float(push.max()))
    face["mouth_points"] = P
    print("MOUTH tucked in: lower half %.2f, %d points by up to %.3f, in movements up to %.3f of an eye's width" % (short, (first > 0).sum(), first.max() / wide, worst / wide), flush=True)
    return skin


def teeth_data(face, d, jaw, skin):
    """Everything teeth.py has to know to give the teeth and the tongue of this character another shape: every tooth
    measured along the curve of its row, and the skin in front of them (jaw: the movement of the mouth before tuck())"""
    P, quads, kind, wide, line = face["mouth_points"], face["mouth_quads"], face["mouth_kind"], float(face["wide"]), face["line"]
    raw, raw_quads = d["mouth_points"], d["mouth_quads"][d["mouth_kind"] == 2]
    many = lambda a, n=5: np.round(a, n).tolist()
    digits = int(np.ceil(-np.log10(wide))) + 4              # (a ten thousandth of an eye's width)
    def outwards(X, Q):                                     # (the page works out the shading from the order of the corners)
        a, b, c, e = (X[Q[:, k]] - X.mean(0) for k in range(4))
        return Q if (np.cross(a, b) * c + np.cross(a, c) * e).sum() > 0 else Q[:, ::-1]
    # the teeth are 32 single pieces: which one a point belongs to, first on Google's own head
    def pieces(Q, count):                                   # every point gets the lowest number of its piece
        got = np.arange(count)
        while True:
            new = got.copy()
            np.minimum.at(new, Q.ravel(), np.repeat(got[Q].min(1), 4))
            if (new == got).all():
                return got
            got = new
    first, of = pieces(raw_quads, len(raw)), pieces(quads[kind == 2], len(P))       # (the finer surface keeps Google's points in front)
    label = {}
    for t in np.unique(first[np.unique(raw_quads)]):
        c = raw[first == t].mean(0)
        label.setdefault(("U" if c[2] > .2315 else "L") + ("L" if c[0] > -.0005 else "R"), []).append((np.arctan2(abs(c[0]), -.05 - c[1]), int(t)))
    named = {row + str(i + 1): t for row, some in label.items() for i, (_, t) in enumerate(sorted(some))}
    assert len(named) == 32 and all(k in named for k in teeth.names()), "The teeth of the face file are not 32 pieces"
    out = {"wide": wide, "front": float(line[:, 1].min()), "corners": [float(line[0, 0]), float(line[-1, 0])], "arch": {}, "jaw": {}, "teeth": {}, "gum": {}, "lips": many(face["lip_colour"])}
    gum = np.unique(quads[kind == 1])
    for row in "UL":
        order = [row + "R" + str(i) for i in range(8, 0, -1)] + [row + "L" + str(i) for i in range(1, 9)]
        ids = [np.where(of == named[k])[0] for k in order]
        C = np.array([P[i][:, :2].mean(0) for i in ids])
        C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
        C = np.r_[[2 * C[0] - C[1]], C, [2 * C[-1] - C[-2]]]
        fine = []                                           # a round curve through the middles of the teeth
        for a, b, c, e in zip(np.r_[C[:1], C[:-2]], C[:-1], C[1:], np.r_[C[2:], C[-1:]]):
            t = np.linspace(0, 1, 20, endpoint=False)[:, None]
            fine.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
        fine = np.r_[np.concatenate(fine), C[-1:]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
        grid = np.linspace(0, s[-1], 161)
        A = np.stack([np.interp(grid, s, fine[:, k]) for k in (0, 1)], 1)
        T = np.gradient(A, axis=0)
        N = np.stack([T[:, 1], -T[:, 0]], 1)                # outwards: from the character's right to its left the front is at -y
        N /= np.linalg.norm(N, axis=1)[:, None]
        inner_ = [np.where(of == named[row + k + "1"])[0] for k in "RL"]
        near = lambda X: np.argmin(np.linalg.norm(A[None] - X[:, None], axis=2), 1)
        zero = np.mean([grid[near(P[i][:, :2])].mean() for i in inner_])
        arch = {"from": float(-zero), "step": float(grid[1]), "x": A[:, 0].tolist(), "y": A[:, 1].tolist(), "nx": N[:, 0].tolist(), "ny": N[:, 1].tolist()}
        out["arch"][row] = arch
        all_ = np.concatenate(ids)
        J = np.linalg.lstsq(np.c_[(P[all_] - P[all_].mean(0)) / wide, np.ones(len(all_))], jaw[all_], rcond=None)[0]
        lin = J[:3] / wide
        out["jaw"][row] = np.r_[lin, [J[3] - P[all_].mean(0) @ lin]].tolist()
        # how wide the place of every tooth in the row is: from the middle between it and its neighbours
        S = []
        for i in ids:
            X = P[i][:, :2]
            j = np.clip(near(X), 1, len(A) - 2)
            tan = np.stack([-N[j, 1], N[j, 0]], 1)
            S.append((grid[j] + ((X - A[j]) * tan).sum(1) - zero, None))
        S = [x[0] for x in S]
        for k, i, s_ in zip(order, ids, S):
            X, Z = P[i][:, :2], P[i][:, 2]
            centre = (s_.min() + s_.max()) / 2
            F = np.array([teeth._along(arch, v) for v in s_])
            o = ((X - F[:, :2]) * F[:, 2:]).sum(1)
            left_ = X - F[:, :2] - o[:, None] * F[:, 2:]
            tip, root = (Z.min(), Z.max()) if row == "U" else (Z.max(), Z.min())
            h = (Z - root) / (tip - root)
            a = s_ - centre
            half = np.array([np.abs(a)[np.abs(h - v) < .09].max(initial=0) for v in np.linspace(0, 1, 11)])
            half = np.where(half > 0, half, np.interp(np.linspace(0, 1, 11), np.linspace(0, 1, 11)[half > 0], half[half > 0]))
            ahead = np.where((o > np.median(o)) & (h > .15))[0]
            check = ahead[:: max(1, len(ahead) // 22)]
            check = np.unique(np.r_[check, np.argmax(h), np.argmax(o)])
            new = np.full(len(P), -1)
            new[i] = np.arange(len(i))
            out["teeth"][k] = {"s": float(centre), "wide": float(np.ptp(s_)), "a": many(a, digits), "o": many(o, digits), "z": many(Z, digits), "rx": many(left_[:, 0], digits),
                               "ry": many(left_[:, 1], digits), "root": float(root), "tall": float(tip - root), "mid": float(o.mean()), "half": many(half, digits),
                               "check": check.tolist(), "quads": outwards(P[i], new[quads[(of[quads] == named[k]).all(1) & (kind == 2)]]).tolist()}
        # the gum that reaches down between the teeth: it has to make room for teeth of another shape
        roots, tips = np.array([[out["teeth"][k]["root"], out["teeth"][k]["tall"]] for k in order]).T
        mine = gum[np.abs(P[gum, 2] - P[all_, 2].mean()) < .5 * wide]
        j = np.clip(near(P[mine][:, :2]), 1, len(A) - 2)
        s_ = grid[j] + (P[mine][:, 0] - A[j, 0]) * -N[j, 1] + (P[mine][:, 1] - A[j, 1]) * N[j, 0] - zero
        of_ = np.argmin(np.abs(s_[:, None] - np.array([out["teeth"][k]["s"] for k in order])[None]), 1)
        h = (P[mine, 2] - roots[of_]) / tips[of_]
        out["gum"][row] = [[int(a), *many(P[a], digits), round(float(b), digits)] for a, b, c in zip(mine, s_, h) if .2 < c < 1.2]
    # the tongue: how far every point is towards the tip, and how far from the middle
    i = np.unique(quads[kind == 3])
    X, go = P[i], face["mouth_Tongue"][i]
    along = (X[:, 1].max() - X[:, 1]) / np.ptp(X[:, 1])
    at = np.linspace(0, 1, 15)
    some = [np.abs(along - v) < .06 for v in at]
    middle = lambda Y, k: np.array([(Y[m][:, k].min() + Y[m][:, k].max()) / 2 for m in some])
    size = lambda k: np.interp(along, at, [np.ptp(X[np.abs(along - v) < .06][:, k]) / 2 for v in at])
    there = [np.polyfit(along[m], (X + go)[m][:, 1], 1) for m in some]         # (how far out the tongue is at this length)
    axis = np.stack([middle(X, 0), middle(X, 2), middle(X + go, 0), [np.polyval(q, v) for q, v in zip(there, at)], middle(X + go, 2)], 1)
    new = np.full(len(P), -1)
    new[i] = np.arange(len(i))
    out["tongue"] = {"points": many(X, digits), "out": many(go, digits), "along": many(along), "across": many(np.clip((X[:, 0] - np.interp(along, at, axis[:, 0])) / size(0), -1, 1)),
                     "axis": many(axis, digits), "back": float(X[:, 1].max()), "deep": float(np.ptp(X[:, 1])), "low": many(size(2), digits), "quads": outwards(X, new[quads[kind == 3]]).tolist(), "moves": {}}
    # the skin in front of the teeth: at rest (the character's own), and Google's face in every movement, once and twice as far
    lo, cell = np.array([line[0, 0] - .5 * wide, line[:, 2].min() - 1.6 * wide]), .05 * wide
    nx, nz = int(np.ceil((line[-1, 0] + .5 * wide - lo[0]) / cell)) + 1, int(np.ceil((line[:, 2].max() + 1.1 * wide - lo[1]) / cell)) + 1
    start, most, unit = float(min(line[:, 1].min(), face["points"][:, 1].min()) - 3 * wide), float(line[:, 1].min() + 1.3 * wide), .001 * wide

    def depths(tree):
        y = []
        for a in range(nx):
            for b in range(nz):
                hit = tree.ray_cast(Vector((lo[0] + a * cell, start, lo[1] + b * cell)), Vector((0, 1, 0)))[0]
                y.append(None if hit is None or hit.y > most else int(round(hit.y / unit)))
        return {"x": float(lo[0]), "z": float(lo[1]), "cell": float(cell), "nx": nx, "nz": nz, "unit": float(unit), "y": y}
    gq = face["quads"]
    tri = np.r_[gq[:, [0, 1, 2]], gq[:, [0, 2, 3]]].tolist()
    skins = {"rest": depths(skin), "still": depths(BVHTree.FromPolygons(face["points"].tolist(), tri)), "moved": {}}
    for k in (str(k) for k in face["names"]):
        most_ = np.linalg.norm(face["mouth_" + k][i], axis=1).max()
        if most_ > 1e-3 * wide and k != "Tongue":
            out["tongue"]["moves"][k] = many(face["mouth_" + k][i], digits)
        if k != "Tongue" and (k == "Jaw" or k.endswith("Lips")):
            skins["moved"][k] = [depths(BVHTree.FromPolygons((face["points"] + much * face["shape_" + k]).tolist(), tri)) for much in (1, 2)]
    out["skins"] = skins
    out["moves"] = sorted(set(skins["moved"]) | set(out["tongue"]["moves"]) | {"Tongue"})
    return out


def moves(face, V, side=None, cut=True):
    """How far each of these points goes in every expression. side: which lip a point belongs to, see sides()"""
    P, quads, wide, names = face["points"], face["quads"], float(face["wide"]), [str(k) for k in face["names"]]
    shape = {k: face["shape_" + k] for k in names}
    tri = np.r_[quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
    live = np.max([np.linalg.norm(v, axis=1) for v in shape.values()], 0) > 1e-3 * wide
    lo, hi = P[live].min(0) - .5 * wide, P[live].max(0) + .5 * wide
    ids = np.where(((V > lo) & (V < hi)).all(1))[0]
    reach = .9 * wide
    # whole small boxes of points that are too far from everything that moves are left out at once
    if len(ids) > 10000:
        size = .2 * wide
        box = np.floor((V[ids] - lo) / size).astype(np.int64)
        boxes, of = np.unique((box[:, 0] << 40) | (box[:, 1] << 20) | box[:, 2], return_inverse=True)
        mid = (np.stack([boxes >> 40, (boxes >> 20) & 0xFFFFF, boxes & 0xFFFFF], 1) + .5) * size + lo
        tree = BVHTree.FromPolygons(P.tolist(), tri[live[tri].any(1)].tolist())
        close = np.array([tree.find_nearest(p, reach + .9 * size)[2] is not None for p in mid.tolist()])
        ids = ids[close[of.reshape(-1)]]
    part = np.zeros(len(ids), np.int8) if side is None else side[ids]
    mine = face["lips"] if side is not None else np.zeros(len(P), np.int8)
    hit, t, dist = np.zeros((len(ids), 3)), np.zeros((len(ids), 3), np.int64), np.full(len(ids), np.inf)
    for lip in np.unique(part):                             # the upper lip only looks at Google's upper lip, and so on
        faces_ = tri[~(mine[tri] == -lip).any(1)] if lip else tri
        tree = BVHTree.FromPolygons(P.tolist(), faces_.tolist())
        here = np.where(part == lip)[0]
        for i, h in zip(here.tolist(), (tree.find_nearest(p, reach) for p in V[ids[here]].tolist())):
            if h[2] is not None:
                hit[i], t[i], dist[i] = h[0], faces_[h[2]], h[3]
    ok = np.isfinite(dist)
    ids, part, hit, t, dist = ids[ok], part[ok], hit[ok], t[ok], dist[ok]
    share = inner(P[t], hit)
    fade = 1 - B._smooth((dist / wide - .15) / .7)         # what stands off the face (hair, an earring) moves less and less
    out = {k: ((v[t] * share[..., None]).sum(1) * fade[:, None]) for k, v in shape.items()}
    Q = V[ids]
    line = face["line"] if "line" in face else face["corners"]
    z = np.interp(Q[:, 0], line[:, 0], line[:, 2])
    past = np.maximum(np.maximum(line[0, 0] - Q[:, 0], Q[:, 0] - line[-1, 0]), 0)
    away = np.hypot(Q[:, 2] - z, past) / wide
    near = np.where((away < .5) & (np.abs(Q[:, 1] - np.interp(Q[:, 0], line[:, 0], line[:, 1])) < .9 * wide))[0]
    if not cut:                                             # the few points of the lips' edge itself: no smoothing possible
        return ids, _edge(face, Q, out, part)
    if len(near):
        grid = _Grid(Q[near], .012 * wide)
        w = np.exp(-(away[near] / .11) ** 4)[:, None]
        up, down = part[near] >= 0, part[near] <= 0
        for k in names:
            D = out[k][near]
            if k not in OPEN or side is None:                 # both lips go the same way: the mouth stays shut
                out[k][near] = D * (1 - w) + grid.smooth(D, 4) * w
            else:                                           # each lip by itself; both agree past the corners
                a, b = grid.smooth(D, 2, up), grid.smooth(D, 2, down)
                got = np.where((part[near] > 0)[:, None], a, np.where((part[near] < 0)[:, None], b, (a + b) / 2))
                out[k][near] = D * (1 - w) + got * w
    for k in names:                                         # what hardly moves stays still: smaller files
        size = np.linalg.norm(out[k], axis=1)
        out[k] *= np.clip((size - .0015 * wide) / (.003 * wide), 0, 1)[:, None]
    return ids, out


def _edge(face, Q, out, part):
    """The edge of a lip: where the mouth stays shut, both lips' edges take the same way"""
    other = moves_of_other(face, Q, -part)
    for k in out:
        if k not in OPEN:
            out[k] = (out[k] + other[k]) / 2
        else:                                               # at the corners both lips are one
            e = np.minimum(np.arange(len(Q)), np.arange(len(Q))[::-1])
            w = np.clip(1 - e / 2, 0, 1)[:, None] * .5
            out[k] = out[k] * (1 - w) + other[k] * w
    return out


def moves_of_other(face, Q, part):
    P, quads, wide = face["points"], face["quads"], float(face["wide"])
    tri = np.r_[quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
    mine = face["lips"]
    tri = tri[~(mine[tri] == -part[0]).any(1)]
    tree = BVHTree.FromPolygons(P.tolist(), tri.tolist())
    found = [tree.find_nearest(p) for p in Q.tolist()]
    t = tri[[h[2] for h in found]]
    share = inner(P[t], np.array([h[0][:] for h in found]))
    return {str(k): (face["shape_" + str(k)][t] * share[..., None]).sum(1) for k in face["names"]}


class _Grid:
    """Points seen from the front, sorted into small cells, to smooth a movement over its neighbours"""
    def __init__(self, Q, cell):
        at = (Q[:, [0, 2]] - Q[:, [0, 2]].min(0)) / cell + .5
        i = np.floor(at).astype(int) + 1
        self.shape = tuple(i.max(0) + 3)
        self.flat = i[:, 0] * self.shape[1] + i[:, 1]
        self.i, self.part = at.astype(int), at - at.astype(int)

    def smooth(self, D, r, pick=None):
        pick = np.ones(len(D), bool) if pick is None else pick
        size = self.shape[0] * self.shape[1]
        many = np.bincount(self.flat[pick], minlength=size).astype(float)
        g = np.stack([soft(np.where(many > 0, np.bincount(self.flat[pick], D[pick, a], size) / np.maximum(many, 1), np.nan).reshape(self.shape), r) for a in range(3)], -1)
        i, f = self.i, self.part
        return sum((((f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]))[:, None] * g[i[:, 0] + a, i[:, 1] + b]) for a in (0, 1) for b in (0, 1))


def on_face(obj, points, wide):
    """The points straight behind these ones on the front of the face (a point set in the page may float before it)"""
    V, _ = B._world(obj)
    P = np.array(list(points.values()), float)
    lo, hi = P.min(0) - 1.5 * wide, P.max(0) + 1.5 * wide
    tri = L.triangles(obj)
    tri = tri[((V > lo) & (V < hi)).all(1)[tri].all(1)]
    if not len(tri):
        return points
    used, flat = np.unique(tri, return_inverse=True)
    tree = BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())
    out = {}
    for k, p in points.items():
        hit = tree.ray_cast(Vector((p[0], lo[1] - wide, p[2])), Vector((0, 1, 0)))[0]
        out[k] = [p[0], hit.y if hit else p[1], p[2]]
    return out


def mouth_of(obj, eyes, mouth=None):
    """The five points of the mouth: the given ones on the face, or found by themselves. Returns (points, found)"""
    wide = float(np.mean([np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values()]))
    if mouth:
        return on_face(obj, mouth, wide), True
    f = fit(obj, eyes)
    X = marks(f["data"], f["X"])
    guess = {k: f["to"](X[list(v)].mean(0)[None])[0].tolist() for k, v in MOUTH_MARKS.items()}
    found = find_mouth(obj, guess, f["wide"])
    return (found, True) if found else (on_face(obj, guess, wide), False)


def spots_of(obj, pins, wide):
    """The places set by hand, on the skin: straight behind the point, or the closest skin (the sides of the jaw)"""
    if not pins:
        return None
    V, _ = B._world(obj)
    ahead = on_face(obj, pins, wide)
    P = np.array(list(pins.values()), float)
    lo, hi = P.min(0) - 2 * wide, P.max(0) + 2 * wide
    tri = L.triangles(obj)
    tri = tri[((V > lo) & (V < hi)).all(1)[tri].all(1)]
    if not len(tri):
        return dict(pins)
    used, flat = np.unique(tri, return_inverse=True)
    tree = BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())
    out = {}
    for k, p in pins.items():
        near = tree.find_nearest(p)[0]
        out[k] = ahead[k] if abs(ahead[k][1] - p[1]) < .5 * wide and not k.startswith("jaw") or near is None else list(near)
    return out


def left_share(face, V):
    """1 on the character's left half of the face, 0 on the right one, soft in between"""
    return B._smooth((V[:, 0] - float(face["middle"])) / (.6 * float(face["wide"])) + .5)


def mixed(name, pieces, left, mix=None):
    """One expression out of its pieces ({piece: how far every point goes}), with the strength of every part of the face"""
    out = 0
    for part, what in RECIPE[name].items():
        l, r = ((mix or {}).get(name) or {}).get(part) or (1, 1)
        if name.startswith("Wink_"):
            l, r = (l, 0) if name.endswith("L") else (0, r)
        much = (r + (l - r) * left)[:, None]
        for k, v in what.items():
            if k in pieces:
                out = out + pieces[k] * v * much
    return out


def save(path, face):
    np.savez_compressed(path, **face)


def clear_mouth(obj, face):
    """Some models are folded in between their lips: that pocket would hang in the open mouth, in front of the new inside.
    Takes away the faces that go to a point well behind the lips and inside the chin (never the skin under it, or the nose)."""
    line, wide = face["line"], float(face["wide"])
    V, M = B._world(obj)
    z, y = np.interp(V[:, 0], line[:, 0], line[:, 2]), line[:, 1].min()
    beside = (V[:, 0] > line[0, 0] - .1 * wide) & (V[:, 0] < line[-1, 0] + .1 * wide) & (V[:, 1] < y + 3 * wide)
    room = beside & (V[:, 2] > z - .5 * wide) & (V[:, 2] < z + .3 * wide) & (V[:, 1] > y + .6 * wide)
    tri = L.triangles(obj)
    tri = tri[(beside & (np.abs(V[:, 2] - z) < 4 * wide))[tri].any(1)]
    if not len(tri) or not room.any():
        return
    used, flat = np.unique(tri, return_inverse=True)
    tree = BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())
    down, inner_ = Vector((0, 0, -1)), []
    for i in np.where(room)[0].tolist():
        hit = tree.ray_cast(Vector((V[i, 0], y - 2 * wide, V[i, 2])), Vector((0, 1, 0)))[0]
        if hit is None or V[i, 1] - hit.y < .6 * wide:
            continue
        at, out = Vector(V[i]) + down * 1e-3 * wide, 0      # below it there is still the underside of the chin
        for _ in range(40):
            hit, n, _, _ = tree.ray_cast(at, down)
            if hit is None:
                break
            if V[i, 2] - hit.z > 3 * wide:
                break
            out += n.z < 0 and V[i, 2] - hit.z > .1 * wide
            at = hit + down * 1e-3 * wide
        if out > 0:
            inner_.append(i)
    if not inner_:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    out = {f for i in inner_ for f in bm.verts[i].link_faces}
    print("MOUTH pocket of the model itself taken out: %d faces" % len(out), flush=True)
    bmesh.ops.delete(bm, geom=list(out), context="FACES")
    bm.to_mesh(obj.data)
    bm.free()


def cut_lips(obj, face):
    """Cuts the surface exactly along the line between the lips. Returns which lip every point belongs to."""
    clear_mouth(obj, face)
    line, wide = face["line"], float(face["wide"])
    V, M = B._world(obj)
    back = np.linalg.inv(M)
    z = np.interp(V[:, 0], line[:, 0], line[:, 2])
    y = np.interp(V[:, 0], line[:, 0], line[:, 1])
    high = (V[:, 2] - z) / wide
    high = np.where(np.abs(high) < 1e-5, 1e-5, high)
    near = (V[:, 0] > line[0, 0] - .1 * wide) & (V[:, 0] < line[-1, 0] + .1 * wide) & (np.abs(high) < .3) & (V[:, 1] > y - .3 * wide) & (V[:, 1] < y + .7 * wide)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    on_cut = bm.verts.layers.int.new("on_cut")               # (both halves of a point that is split in two keep the mark)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    E = np.empty(len(obj.data.edges) * 2, np.int32)
    obj.data.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    over = np.where(near[E].all(1) & (high[E[:, 0]] * high[E[:, 1]] < 0))[0]
    fresh, touched = set(), set()
    for i in over:
        a, b = E[i]
        t = high[a] / (high[a] - high[b])
        low_, top_ = 0., 1.                                 # (the line is curved and an edge can be long: closer in steps)
        for _ in range(12):
            x = V[a, 0] + t * (V[b, 0] - V[a, 0])
            off = V[a, 2] + t * (V[b, 2] - V[a, 2]) - np.interp(x, line[:, 0], line[:, 2])
            low_, top_ = (t, top_) if off * high[a] > 0 else (low_, t)
            t = (low_ + top_) / 2
        x = V[a, 0] + t * (V[b, 0] - V[a, 0])
        if not line[0, 0] < x < line[-1, 0]:
            continue
        e = bm.edges[i]
        touched.update(e.link_faces)
        fresh.add((e, bm.verts[int(a)], float(t)))
    made = {bmesh.utils.edge_split(e, a, t)[1] for e, a, t in fresh}
    for v in made:
        v[on_cut] = 1
    slit = []
    for f in touched:
        two = [v for v in f.verts if v in made]
        if len(two) == 2:
            e = bm.edges.get(two)
            if e is None:
                bmesh.utils.face_split(f, two[0], two[1])
                e = bm.edges.get(two)
            slit.append(e)
    if len(slit) < 20:
        bm.free()
        return None
    bmesh.ops.split_edges(bm, edges=list(set(slit)))
    many = [f for f in {f for v in bm.verts if v.index < 0 or v.index >= len(V) or v in made for f in v.link_faces} if len(f.verts) > 3]
    bmesh.ops.triangulate(bm, faces=many)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    total = len(bm.verts)
    P = np.empty((total, 3))
    side = np.zeros(total, np.int8)
    for v in bm.verts:
        P[v.index] = v.co
    P = P @ M[:3, :3].T + M[:3, 3]
    side = sides(P, line, wide)
    above = P[:, 2] - np.interp(P[:, 0], line[:, 0], line[:, 2])
    mark = np.array([v[on_cut] for v in bm.verts], bool)
    for i in np.where(mark & (side != 0))[0]:   # on the cut itself: the side its faces lie on
        fs = bm.verts[int(i)].link_faces
        far = [above[v.index] for f in fs for v in f.verts if not mark[v.index]]
        if far:
            side[i] = 1 if max(far, key=abs) >= 0 else -1
    bm.verts.layers.int.remove(on_cut)
    bm.to_mesh(obj.data)
    bm.free()
    print("CUT edges %d, new points %d" % (len(slit), total - len(V)), flush=True)
    return side


def lip_colour(obj, face):
    """The colour of the character's own lips, a little above and below the line between them (as in its picture)"""
    line, wide = face["line"], float(face["wide"])
    m = line[32]
    seen = front(obj, (m[0] - .5 * wide, m[0] + .5 * wide), (m[2] - .16 * wide, m[2] + .12 * wide), (m[1] - .8 * wide, m[1] + wide), 60)
    return np.array([.55, .28, .25]) if seen is None else np.nanmedian(seen[2].reshape(-1, 3), 0)


def close_gum(P, Q, kind, pieces):
    """The gum has a hole under every tooth: closed, for teeth that are narrower, or gone"""
    E = np.concatenate([Q[kind == 1][:, [k, (k + 1) % 4]] for k in range(4)])
    there = {(a, b) for a, b in E.tolist()}
    after = {b: a for a, b in there if (b, a) not in there}              # the rims, against the direction of the faces beside them
    loops = []
    while after:
        a = next(iter(after))
        loop = []
        while a in after:
            loop.append(a)
            a = after.pop(a)
        loops.append(loop)
    loops = [r for r in loops if len(r) < 60 and len(r) % 2 == 0]        # (not the long rim at the back)
    print("GUM holes closed: %d" % len(loops), flush=True)
    for r in loops:
        n = len(P)
        P = np.r_[P, [P[r].mean(0)]]
        pieces = {k: np.r_[v, [v[r].mean(0)]] for k, v in pieces.items()}
        new = [[r[k], r[k + 1], r[(k + 2) % len(r)], n] for k in range(0, len(r), 2)]
        Q, kind = np.r_[Q, np.array(new, Q.dtype)], np.r_[kind, np.ones(len(new), kind.dtype)]
    return P, Q, kind, pieces


def mouth_object(face, names, mix, look, live=False):
    """The inside of the mouth as one part with one small picture. look: the shape and the colours of the teeth and the
    tongue (see teeth.py). live: without the teeth and the tongue, the page puts those in by itself"""
    P, Q, kind, wide = face["mouth_points"], face["mouth_quads"], face["mouth_kind"], float(face["wide"])
    keep = np.isin(kind, (0, 1))                # the skin and the gums stay as they are
    used, flat = np.unique(Q[keep], return_inverse=True)
    P, Q, kind = P[used], flat.reshape(-1, 4), kind[keep]
    pieces = {str(k): face["mouth_" + str(k)][used] for k in face["names"]}
    P, Q, kind, pieces = close_gum(P, Q, kind, pieces)
    # every kind has its own band in the picture; along it the colour goes from the front of the mouth to the back
    deep = np.clip((P[:, 1] - face["line"][:, 1].min()) / (2.2 * wide), 0, 1)
    line = face["line"]                         # (and darker towards the corners: hardly any light gets there)
    beside = np.abs(P[:, 0] - (line[0, 0] + line[-1, 0]) / 2) / ((line[-1, 0] - line[0, 0]) / 2)
    deep = np.clip(deep + .45 * B._smooth((beside - .45) / .6), 0, 1)
    if not live:
        new = teeth.make(json.loads(str(face["teeth"])), look)
        count, more = len(P), len(new["points"])
        for i, _, _, _, z in new["gums"]:
            P[np.searchsorted(used, i), 2] = z
        P, deep = np.r_[P, np.array(new["points"])], np.r_[deep, new["deep"]]
        quads = np.array(new["quads"], np.int64)
        Q, kind = np.r_[Q, quads + count], np.r_[kind, np.array(new["kind"], np.int8)[quads[:, 0]]]
        pieces = {k: np.r_[v, np.array(new["moves"][k]) if k in new["moves"] else np.zeros((more, 3))] for k, v in pieces.items()}
    me = bpy.data.meshes.new("Mouth")
    me.from_pydata(P.tolist(), [], Q.tolist())
    o = bpy.data.objects.new("Mouth", me)
    bpy.context.scene.collection.objects.link(o)
    me.shade_smooth()
    ramps = teeth.ramps(look, face["lip_colour"].tolist())
    wide_, band, many = 256, 32, len(ramps)
    px = np.ones((band * many, wide_, 4), np.float32)
    t = np.linspace(0, 1, wide_)
    for i, ramp in enumerate(ramps):
        for a in range(3):
            px[i * band:(i + 1) * band, :, a] = np.interp(t, [p[0] for p in ramp], [p[1][a] for p in ramp])
    image = bpy.data.images.new("Mouth", wide_, band * many, alpha=True)
    image.pixels.foreach_set(px.ravel())
    image.pack()
    uv = np.stack([np.clip(deep[Q], .004, .996), np.repeat(((kind + .5) / many)[:, None], 4, 1)], -1)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    mat = bpy.data.materials.new("Mouth")
    mat.use_nodes = True
    nodes = mat.node_tree
    p = next(n for n in nodes.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Roughness"].default_value = .38
    tex = nodes.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nodes.links.new(tex.outputs[0], p.inputs["Base Color"])
    me.materials.append(mat)
    bm = bmesh.new()                            # every part looks outwards, the skin behind the lips looks into the mouth
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.recalc_face_normals(bm, faces=[f for f in bm.faces if kind[f.index] > 0])
    skin = [f for f in bm.faces if kind[f.index] == 0]
    bmesh.ops.recalc_face_normals(bm, faces=skin)
    middle = P[np.unique(Q[kind == 0])].mean(0)
    if np.mean([np.dot(f.normal, middle - np.array(f.calc_center_median())) * f.calc_area() for f in skin]) < 0:
        bmesh.ops.reverse_faces(bm, faces=skin)
    bm.to_mesh(me)
    bm.free()
    o.shape_key_add(name="Basis")
    for k in names:
        key = o.shape_key_add(name=str(k), from_mix=False)
        key.data.foreach_set("co", (P + (pieces[k] if k in pieces else mixed(k, pieces, left_share(face, P), mix))).astype(np.float32).ravel())
        key.value = 0
    return o


def add(body, others, face, mix=None, pieces=False, look=None):
    """The shapes on the body and on the parts of the new eyes (others). The eyeballs stay, and the lids slide over
    them. Where the lips can be cut the character gets a mouth that opens. mix: the strength of every part, see RECIPE.
    pieces: the shapes are the single pieces, for the page, which mixes them itself and puts in the teeth and the tongue.
    look: the shape and the colours of the teeth and the tongue.
    Returns (the names of the expressions, the mouth)."""
    names = list(RECIPE)
    balls, side, mouth = [], None, None
    for o in others:
        if o.name.startswith("Eye_"):
            V = L.coords(o)
            M = np.array(o.matrix_world)
            balls.append((M[:3, 3], float(np.linalg.norm(V @ M[:3, :3].T, axis=1).max())))
    if "line" in face:
        side = cut_lips(body, face)
        if side is not None:
            mouth = True
    keys = {k.name for o in [body] + list(others) if o.type == "MESH" and o.data.shape_keys for k in o.data.shape_keys.key_blocks}
    names = [k for k in names if (mouth or k in CLOSED) and (not k.startswith("Wink_") or "EyeBlink" + k[4:] in keys)]
    made = [str(k) for k in face["names"] if mouth or k not in OPEN] if pieces else names
    if mouth:
        mouth = mouth_object(face, made, mix, look, live=pieces)
    count = 0
    for o in [body] + list(others):
        if o.type != "MESH" or o.name.startswith(("Eye_", "Clothes")):
            continue
        V, M = B._world(o)
        ids, shift = moves(face, V, side if o is body else None)
        if not pieces:
            left = left_share(face, V[ids])
            shift = {k: mixed(k, shift, left, mix) for k in names}
        back = np.linalg.inv(M[:3, :3]).T
        rest = L.coords(o)
        if not o.data.shape_keys:
            o.shape_key_add(name="Basis")
        for k in made:
            P = V[ids] + shift[k]
            for c, R in balls:
                was, now = np.linalg.norm(V[ids] - c, axis=1), np.linalg.norm(P - c, axis=1)
                P += (P - c) / np.maximum(now, 1e-9)[:, None] * (np.maximum(was - now, 0) * (1 - B._smooth((was / R - 1.15) / .35)))[:, None]
            co = rest.copy()
            co[ids] += (P - V[ids]) @ back
            blink = o.data.shape_keys.key_blocks.get("EyeBlink" + k[4:]) if k.startswith("Wink_") else None
            if blink:                           # a wink is the blink of one eye, with its cheek and the corner of the mouth
                shut = np.empty(len(rest) * 3, np.float32)
                blink.data.foreach_get("co", shut)
                co += shut.reshape(-1, 3) - rest
            key = o.shape_key_add(name=k, from_mix=False)
            key.data.foreach_set("co", co.astype(np.float32).ravel())
            key.value = 0
        count += len(ids)
    if count < 100:
        L.fail("The expressions did not reach the face. Make them again in the Expressions step.")
    return names, mouth


def to_skeleton(body, mouth):
    """The mouth follows the head, and becomes one mesh with the body"""
    names = {g.index: g.name for g in body.vertex_groups}
    V, _ = B._world(body)
    M, _ = B._world(mouth)
    share = {}
    lips = np.array([(M[:, 0].min() + M[:, 0].max()) / 2, M[:, 1].min(), (M[:, 2].min() + M[:, 2].max()) / 2])
    for i in np.argsort(np.linalg.norm(V - lips, axis=1))[:400]:
        for g in body.data.vertices[int(i)].groups:
            share[names[g.group]] = share.get(names[g.group], 0) + g.weight
    total = sum(share.values()) or 1
    share = {k: v / total for k, v in share.items() if v / total > .01} or {"head": 1.}
    print("MOUTH follows", {k: round(v, 3) for k, v in share.items()}, flush=True)
    for k, v in share.items():
        mouth.vertex_groups.new(name=k).add(range(len(mouth.data.vertices)), v, "REPLACE")
    bpy.ops.object.select_all(action="DESELECT")
    body.hide_set(False)
    mouth.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
