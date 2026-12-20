# Moonlit Studio, the blink: finds the eyes on a character's face and builds the two blink shapes.
#
# An eye is described by its outline, eight points on the face (the model's own axes, Z up, the face looks to -Y):
#   {"inner": p, "outer": p, "upper": [p, p, p], "lower": [p, p, p]}
# inner / outer are the two corners; upper and lower are three points each along the lid edges, from the inner
# corner to the outer one. "L" is the character's own left eye (at +X), "R" its right eye.
#
# find_eyes   proposes the outlines from the painted picture (the whites of the eyes, seen from the front)
# add_blink   makes the shape keys EyeBlink_L and EyeBlink_R: the upper lid slides down over the eye to the lower lid
import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import studio_lib as L

NAMES = {"L": "EyeBlink_L", "R": "EyeBlink_R"}


def _world(obj):
    M = np.array(obj.matrix_world)
    return L.coords(obj) @ M[:3, :3].T + M[:3, 3], M


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ finding the eyes
def face_picture(obj, z0, res=300):
    """The head seen straight from the front, as small pictures: its colour, how deep each spot lies (y) and where
    on the model it is. Rays are sent from in front of the face onto everything above z0 (the neck)."""
    V, _ = _world(obj)
    me = obj.data
    tri, loops, mat = L.triangle_facts(me)
    keep = np.where(V[tri][:, :, 2].min(1) > z0)[0]
    if len(keep) < 50:
        return None
    tri, loops, mat = tri[keep], loops[keep], mat[keep]
    used = np.unique(tri)
    lo, hi = V[used].min(0), V[used].max(0)
    cell = (hi[0] - lo[0]) / res
    rows = max(8, int((hi[2] - lo[2]) / cell))
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    tree = BVHTree.FromPolygons(V[used].tolist(), remap[tri].tolist())
    depth = np.full((rows, res), np.nan)
    hit = np.full((rows, res), -1, np.int64)
    where = np.zeros((rows, res, 3))
    start_y, way = float(lo[1] - 1.0), Vector((0, 1, 0))
    for r in range(rows):
        z = lo[2] + (r + 0.5) * cell
        for c in range(res):
            loc, normal, index, dist = tree.ray_cast(Vector((lo[0] + (c + 0.5) * cell, start_y, z)), way)
            if loc is not None and normal.y < 0:
                depth[r, c] = loc.y
                hit[r, c] = index
                where[r, c] = loc
    # the colour under every hit, from the painted picture
    colour = np.zeros((rows, res, 3), np.float32)
    uv = np.empty(len(me.loops) * 2, np.float32)
    if me.uv_layers:
        (me.uv_layers.active or me.uv_layers[0]).data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        ok = hit >= 0
        t = hit[ok]
        A, B, C = (V[tri[t][:, i]] for i in range(3))
        P = where[ok]
        v0, v1, v2 = B - A, C - A, P - A
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-20, 1e-20, d00 * d11 - d01 * d01)
        b1 = (d11 * d20 - d01 * d21) / den
        b2 = (d00 * d21 - d01 * d20) / den
        at = uv[loops[t][:, 0]] * (1 - b1 - b2)[:, None] + uv[loops[t][:, 1]] * b1[:, None] + uv[loops[t][:, 2]] * b2[:, None]
        got = np.zeros((len(t), 3), np.float32)
        for index, slot in enumerate(obj.material_slots):
            node = L.base_node(slot.material)
            mine = mat[t] == index
            if node is None or not mine.any():
                if mine.any():
                    got[mine] = 0.5
                continue
            px = L.pixels(node.image)
            h, w = px.shape[:2]
            got[mine] = px[np.clip((at[mine, 1] % 1.0 * h).astype(int), 0, h - 1), np.clip((at[mine, 0] % 1.0 * w).astype(int), 0, w - 1), :3]
        colour[ok] = got
    return {"colour": colour, "depth": depth, "lo": lo, "hi": hi, "cell": cell, "rows": rows, "res": res}


def _blobs(mask):
    """The separate patches of a small yes/no picture, as lists of (row, column)"""
    seen = np.zeros_like(mask)
    out = []
    for r, c in np.argwhere(mask):
        if seen[r, c]:
            continue
        patch, todo = [], [(r, c)]
        seen[r, c] = True
        while todo:
            a, b = todo.pop()
            patch.append((a, b))
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = a + da, b + db
                if 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1] and mask[x, y] and not seen[x, y]:
                    seen[x, y] = True
                    todo.append((x, y))
        out.append(np.array(patch))
    return out


def _grow(mask, by):
    out = mask.copy()
    for _ in range(by):
        m = out.copy()
        m[1:, :] |= out[:-1, :]
        m[:-1, :] |= out[1:, :]
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


def find_eyes(obj, neck, debug=None):
    """Proposes the outline of both eyes. Returns ({"L": eye, "R": eye}, found): found is False when the whites of
    the eyes were not seen in the picture and the outlines are only a usual guess for the user to move."""
    neck = dict(neck or {})
    if neck.get("found") == "stub" and neck.get("whole") is not None:
        # a head with hair down to the shoulders has no narrow place to see: the top of the hair was taken for the
        # end of the neck, and the face lies below it. The neck's lower end is known, so the face is looked for above that.
        low = dict(neck, z=neck["whole"], found="whole")
        tall = float(neck["top"]) - float(neck["whole"])
        for share in (0.25, 0.0, 0.4):
            eyes, found = find_eyes(obj, dict(low, z=neck["whole"] + share * tall), debug)
            if found:
                return eyes, found
    neck = neck or None
    V, _ = _world(obj)
    size = np.ptp(V, 0)
    if neck and neck.get("z") is not None:
        z0 = float(neck["z"])
    else:                                       # no neck known: a whole body shows its top, a head alone all of itself
        z0 = float(V[:, 2].min() + (0.8 * size[2] if size[2] > 2.5 * size[0] else -0.01 * size[2]))
    pic = face_picture(obj, z0)
    if pic is None:
        return None, False
    colour, depth, lo, cell, rows, res = pic["colour"], pic["depth"], pic["lo"], pic["cell"], pic["rows"], pic["res"]
    seen = np.isfinite(depth)
    cols = np.where(seen.any(0))[0]
    # the face itself (not the hair round it): the front half of what the rays met
    near = seen & (depth < np.nanmin(depth) + 0.45 * (np.nanmax(depth) - np.nanmin(depth)))
    mid_c = float(np.median(np.argwhere(near)[:, 1]))
    face_rows = np.where(near.any(1))[0]
    face_lo, face_hi = face_rows.min(), face_rows.max()
    face_wide = max(8.0, float(np.ptp(np.argwhere(near)[:, 1])))

    def at(r, c):
        """The place on the face under a spot of the picture"""
        r, c = int(np.clip(round(r), 0, rows - 1)), int(np.clip(round(c), 0, res - 1))
        if not seen[r, c]:
            spots = np.argwhere(seen)
            r, c = spots[np.argmin(((spots - (r, c)) ** 2).sum(1))]
        return [float(lo[0] + (c + 0.5) * cell), float(depth[r, c]), float(lo[2] + (r + 0.5) * cell)]

    eyes, found = {}, False
    low, high = colour.min(2), colour.max(2)
    white = near & (low > 0.55) & (high - low < 0.22)
    band = np.zeros_like(white)
    band[int(face_lo + 0.30 * (face_hi - face_lo)):int(face_lo + 0.80 * (face_hi - face_lo))] = True
    white &= band
    join = max(2, int(round(0.035 * face_wide)))
    groups = []
    for patch in _blobs(_grow(white, join)):
        own = patch[white[patch[:, 0], patch[:, 1]]]
        if len(own) < 6:
            continue
        r0, c0, r1, c1 = own[:, 0].min(), own[:, 1].min(), own[:, 0].max(), own[:, 1].max()
        if (c1 - c0) > 0.40 * face_wide:
            continue                            # far too wide for an eye (teeth, a white hair band)
        groups.append({"own": own, "r": own[:, 0].mean(), "c": own[:, 1].mean(), "n": len(own), "box": (r0, c0, r1, c1)})
    best, best_score = None, -1e9
    for a in groups:
        for b in groups:
            apart = (b["c"] - a["c"]) / face_wide
            if apart < 0.15 or apart > 0.7 or a["box"][3] >= b["box"][1]:
                continue                        # two eyes: side by side, a nose between them
            score = (np.log(a["n"] + b["n"]) + 2 * min(a["n"], b["n"]) / max(a["n"], b["n"])
                     - 25 * abs(a["r"] - b["r"]) / face_wide - 4 * abs((a["c"] + b["c"]) / 2 - mid_c) / face_wide)
            if score > best_score:
                best, best_score = (a, b), score
    if best is not None:
        found = True
        for g in best:
            is_left_eye = g is best[1]                                      # the character's own left eye is at +X
            r0, c0, r1, c1 = g["box"]
            own = g["own"]
            wide0 = max(3, c1 - c0)
            usual = float(np.median(depth[own[:, 0], own[:, 1]]))
            pad_c, pad_r = max(2, int(0.35 * wide0)), max(2, int(0.5 * (r1 - r0)) + 2)
            R0, R1 = max(0, r0 - pad_r), min(rows - 1, r1 + pad_r)
            C0, C1 = max(0, c0 - pad_c), min(res - 1, c1 + pad_c)
            # the skin colour, from just under the eye
            under = colour[max(0, R0 - 2 * (r1 - r0 + 1)):max(1, R0), c0:c1 + 1].reshape(-1, 3)
            skin = np.median(under, 0) if len(under) else np.array([0.8, 0.6, 0.5])
            inside = np.zeros_like(white)
            inside[R0:R1 + 1, C0:C1 + 1] = True
            # the open eye: what is neither skin, nor the dark painted lashes and liner round it, nor hair in front
            eye = (inside & seen & ((np.abs(colour - skin).sum(2) > 0.45) | white) & (colour.max(2) >= 0.3)
                   & (depth > usual - 0.3 * wide0 * cell))
            keep = np.zeros_like(eye)
            for patch in _blobs(eye):
                if white[patch[:, 0], patch[:, 1]].any():
                    keep[patch[:, 0], patch[:, 1]] = True
            spots = np.argwhere(keep)
            ca, cb = int(spots[:, 1].min()), int(spots[:, 1].max())
            wide = max(2, cb - ca)
            corner_r = lambda c: float(np.median(spots[np.abs(spots[:, 1] - c) <= max(1.0, 0.06 * wide), 0]))
            ra, rb = corner_r(ca), corner_r(cb)
            # the two lid edges as smooth lines through the top and the bottom of the eye, column by column
            cols_here = np.unique(spots[:, 1])
            sv = (cols_here - ca) / wide
            line = ra + (rb - ra) * sv
            top = np.array([spots[spots[:, 1] == c, 0].max() for c in cols_here])
            bottom = np.array([spots[spots[:, 1] == c, 0].min() for c in cols_here])

            def lid_line(rows_at, upper):
                ok = (sv > 0.04) & (sv < 0.96)
                k = np.sqrt(np.clip(sv * (1 - sv), 0, None))
                A = np.stack([k, k * sv, k * sv * sv], 1)
                hv = (rows_at - line) / wide
                fit = np.array([0.5 if upper else -0.2, 0, 0])
                for _ in range(3):
                    if ok.sum() < 4:
                        break
                    fit = np.linalg.lstsq(A[ok], hv[ok], rcond=None)[0]
                    miss = hv - A @ fit                 # a gap in the eye's colour reads too far inside: dropped
                    ok &= (miss > -0.03) if upper else (miss < 0.03)
                return lambda share: (ra + (rb - ra) * share + wide * float(
                    np.sqrt(share * (1 - share)) * (fit[0] + fit[1] * share + fit[2] * share * share)), ca + share * wide)
            upper_at, lower_at = lid_line(top, True), lid_line(bottom, False)
            left, right = (ra, ca), (rb, cb)                                # picture left = the model's -X
            inner, outer = (left, right) if is_left_eye else (right, left)
            shares = (0.25, 0.5, 0.75) if is_left_eye else (0.75, 0.5, 0.25)   # always from the inner corner outwards
            # a strand of hair in front of the eye must not pull the outline forward
            wide_m = wide * cell

            def on_face(p):
                if abs(p[1] - usual) > 0.3 * wide_m:
                    p[1] = usual
                return p
            eyes["L" if is_left_eye else "R"] = {
                "inner": on_face(at(*inner)), "outer": on_face(at(*outer)),
                "upper": [on_face(at(*upper_at(s))) for s in shares], "lower": [on_face(at(*lower_at(s))) for s in shares]}
        # an eye half under the hair: it gets the other eye's outline, mirrored
        if len(eyes) == 2:
            size = {k: abs(e["outer"][0] - e["inner"][0]) for k, e in eyes.items()}
            small, big = sorted(size, key=size.get)
            if size[small] < 0.8 * size[big]:
                mid_x = (eyes["L"]["inner"][0] + eyes["R"]["inner"][0]) / 2
                shift = eyes[small]["inner"][0] - (2 * mid_x - eyes[big]["inner"][0])
                turn = lambda p: [2 * mid_x - p[0] + shift, p[1], p[2]]
                eyes[small] = {"inner": turn(eyes[big]["inner"]), "outer": turn(eyes[big]["outer"]),
                               "upper": [turn(p) for p in eyes[big]["upper"]], "lower": [turn(p) for p in eyes[big]["lower"]]}
    if len(eyes) < 2:
        # nothing sure: a usual place for eyes, for the user to move
        found = False
        r = face_lo + 0.55 * (face_hi - face_lo)
        w, h = 0.20 * face_wide, 0.045 * face_wide
        for side, sign in (("L", 1), ("R", -1)):
            c_in, c_out = mid_c + sign * 0.13 * face_wide, mid_c + sign * (0.13 * face_wide + w)
            eyes[side] = {"inner": at(r, c_in), "outer": at(r, c_out),
                          "upper": [at(r + h * k, c_in + (c_out - c_in) * s) for s, k in ((0.25, 0.8), (0.5, 1.0), (0.75, 0.8))],
                          "lower": [at(r - h * k, c_in + (c_out - c_in) * s) for s, k in ((0.25, 0.8), (0.5, 1.0), (0.75, 0.8))]}
    if debug:
        img = bpy.data.images.new("blink_debug", res, rows)
        px = np.ones((rows, res, 4), np.float32)
        px[:, :, :3] = np.where(seen[:, :, None], colour, 0.15)
        px[white] = (0, 1, 0, 1)
        for eye in eyes.values():
            for p in [eye["inner"], eye["outer"]] + eye["upper"] + eye["lower"]:
                r, c = int((p[2] - lo[2]) / cell), int((p[0] - lo[0]) / cell)
                px[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = (1, 0, 1, 1)
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = debug
        img.file_format = "PNG"
        img.save()
    return eyes, found


# ------------------------------------------------------------------------------------------------ an eye from two drawn lines
def from_lines(eyes):
    """The user draws two lines across each eye: "top" along the edge of the upper lid and "bottom" along the lower
    one. The top line comes down onto the bottom line. Such an eye gets its two corners (the ends of the bottom
    line) and three points on each line, like a found outline; the lines themselves are kept and give the exact lids."""
    out = {}
    for side, e in eyes.items():
        if not (e.get("top") and e.get("bottom")):
            out[side] = e
            continue
        name = "left" if side == "L" else "right"
        T, B = (np.array(e[k], float) for k in ("top", "bottom"))
        T, B = T[np.argsort(T[:, 0])], B[np.argsort(B[:, 0])]
        if np.ptp(B[:, 0]) < 1e-5 or np.ptp(T[:, 0]) < 1e-5:
            raise ValueError("a line across the %s eye is too short" % name)

        def along(P, share):
            x = P[0, 0] + share * (P[-1, 0] - P[0, 0])
            return [float(x), float(np.interp(x, P[:, 0], P[:, 1])), float(np.interp(x, P[:, 0], P[:, 2]))]
        a, b = B[0].tolist(), B[-1].tolist()            # the character's own left eye: its inner corner is at the smaller x
        shares = (0.25, 0.5, 0.75) if side == "L" else (0.75, 0.5, 0.25)
        out[side] = {"inner": a if side == "L" else b, "outer": b if side == "L" else a,
                     "upper": [along(T, s) for s in shares], "lower": [along(B, s) for s in shares],
                     "top": T.tolist(), "bottom": B.tolist(), **({"brow": e["brow"]} if e.get("brow") else {})}
    return out


# ------------------------------------------------------------------------------------------------ making the blink
# ------------------------------------------------------------------------------------------------ making the blink
class Eye:
    """One eye's outline as a frame of its own: s runs from the inner corner (0) to the outer one (1), h is the
    height above the line through the corners, d the depth towards the viewer. All in units of the eye's width."""

    def __init__(self, eye):
        I, O = np.array(eye["inner"], float), np.array(eye["outer"], float)
        self.origin, self.wide = I, float(np.linalg.norm(O - I))
        if self.wide < 1e-6:
            raise ValueError("the two corners of an eye are in the same place")
        self.a = (O - I) / self.wide
        up = np.array([0, 0, 1.0]) - self.a[2] * self.a
        self.u = up / np.linalg.norm(up)
        self.f = np.cross(self.a, self.u)
        if self.f[1] > 0:
            self.f = -self.f                    # out of the face: towards -Y
        U, Lw = self.to(np.array(eye["upper"], float)), self.to(np.array(eye["lower"], float))
        self.pu, self.pl = self._curve(U), self._curve(Lw)
        self.points = np.vstack([[0, 0, 0], [1, 0, 0], U, Lw])
        # the eyebrow's lower edge, when it was found before (heights at 25 places along the eye)
        self.brow = None
        if eye.get("brow"):
            Q = self.to(np.array(eye["brow"], float))
            Q = Q[np.argsort(Q[:, 0])]
            self.brow = np.interp(np.linspace(0, 1, 25), Q[:, 0], Q[:, 1])
        # two lines drawn by the user give the lid edges exactly (else: smooth curves through the outline's points)
        self.drawn = None
        if eye.get("top") and eye.get("bottom"):
            def profile(line):
                Q = self.to(np.array(line, float))
                Q = Q[(Q[:, 0] > 0.02) & (Q[:, 0] < 0.98)]
                Q = Q[np.argsort(Q[:, 0])]
                return np.concatenate([[0.0], Q[:, 0], [1.0]]), np.concatenate([[0.0], Q[:, 1], [0.0]])
            self.drawn = (profile(eye["top"]), profile(eye["bottom"]))
            more = np.linspace(0.1, 0.9, 9)
            self.points = np.vstack([self.points] + [np.stack([more, np.interp(more, *p), np.zeros(9)], 1) for p in self.drawn])
            self.points[8:, 2] = np.median(self.points[:8, 2])

    def to(self, P):
        Q = (P - self.origin) / self.wide
        return np.stack([Q @ self.a, Q @ self.u, Q @ self.f], -1)

    @staticmethod
    def _curve(P):
        # h = sqrt(s (1 - s)) * (a + b s + c s^2): closed at both corners, through the three points
        s = np.clip(P[:, 0], 0.05, 0.95)
        k = np.sqrt(s * (1 - s))
        return np.linalg.lstsq(np.stack([k, k * s, k * s * s], 1), P[:, 1], rcond=None)[0]

    def lids(self, s):
        """The height of the upper and the lower lid edge at s"""
        s = np.clip(s, 0, 1)
        k = np.sqrt(s * (1 - s))
        zu = k * (self.pu[0] + self.pu[1] * s + self.pu[2] * s * s)
        zl = k * (self.pl[0] + self.pl[1] * s + self.pl[2] * s * s)
        if self.drawn is not None:
            zu, zl = np.interp(s, *self.drawn[0]), np.interp(s, *self.drawn[1])
        return np.maximum(zu, zl), zl


BAND, REACH, PUSH, SQUASH = 0.10, 0.50, 0.03, 0.05
BROW_GAP = 0.03         # what is left between the moving skin and the eyebrow
# of the eye's width: the lid edge that moves in one piece, how far up the skin may stretch, how far a closed lid
# stands in front of a separate eyeball; SQUASH: how thin the closed eye is, as a share of the open one


def _region(eye, Q, normal_f):
    """The points of the model round one eye (surfaces that look out of the face only)"""
    zu, zl = eye.lids(Q[:, 0])
    return ((Q[:, 0] > -0.15) & (Q[:, 0] < 1.15) & (Q[:, 1] > zl.min() - 0.3) & (Q[:, 1] < zu.max() + REACH + 0.4)
            & (np.abs(Q[:, 2]) < 0.6) & (normal_f > -2.0))


def _face_points(obj, eye, Q, near):
    """Which of the points round the eye belong to the face itself: those reached from the outline along the
    mesh's own edges. A strand of hair in front of the eye is another piece and is left alone."""
    me = obj.data
    E = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    # points at the same place (a model file splits them along the seams of its picture) count as one
    _, same = np.unique(np.round(Q[near] * 2e4).astype(np.int64), axis=0, return_inverse=True)
    same = same.ravel()
    where = np.full(len(Q), -1, np.int64)
    where[near] = same
    e = where[E]
    e = e[(e[:, 0] >= 0) & (e[:, 1] >= 0)]
    n = int(same.max()) + 1
    first = np.concatenate([e[:, 0], e[:, 1]])
    order = np.argsort(first, kind="stable")
    other = np.concatenate([e[:, 1], e[:, 0]])[order]
    begin = np.searchsorted(first[order], np.arange(n + 1))
    q = Q[near]
    d2 = ((q[:, None, :2] - eye.points[None, :, :2]) ** 2).sum(2)
    seed = ((d2 < 0.08 ** 2) & (np.abs(q[:, None, 2] - eye.points[None, :, 2]) < 0.15)).any(1)
    reach = np.zeros(n, bool)
    reach[same[seed]] = True
    todo = list(np.where(reach)[0])
    while todo:
        v = todo.pop()
        for w in other[begin[v]:begin[v + 1]]:
            if not reach[w]:
                reach[w] = True
                todo.append(w)
    return reach[same]


def brow_edge(eye, pic):
    """The lower edge of the eyebrow over one eye, read from the head's picture: 25 heights above the eye's own axis
    (in eye widths, at s = 0..1), or None when the face has no eyebrow that can be told from the skin. The eyebrow is
    the big dark patch above the eye: lashes and the crease of the lid are thin and are rubbed out first."""
    colour, depth, lo, cell = pic["colour"], pic["depth"], pic["lo"], pic["cell"]
    rows, res = depth.shape
    step = 0.0125
    ss, hh = np.arange(-0.1, 1.1, step), np.arange(-0.4, 1.3, step)
    G = eye.origin + (ss[None, :, None] * eye.a + hh[:, None, None] * eye.u) * eye.wide
    r, c = ((G[..., 2] - lo[2]) / cell).astype(int), ((G[..., 0] - lo[0]) / cell).astype(int)
    ok = (r >= 0) & (r < rows) & (c >= 0) & (c < res)
    r, c = np.clip(r, 0, rows - 1), np.clip(c, 0, res - 1)
    ok &= np.isfinite(depth[r, c])
    front = ((np.stack([G[..., 0], np.where(ok, depth[r, c], 0), G[..., 2]], -1) - eye.origin) @ eye.f) / eye.wide
    ok &= front < 0.9                                           # (hair well in front of the face; an eyebrow stands out too)
    light = colour[r, c] @ np.array([0.3, 0.59, 0.11])
    zu, zl = eye.lids(ss)
    over = ok & (hh[:, None] > zu + 0.05)
    if over.sum() < 500:
        return None
    skin = np.percentile(light[over], 65)                       # most of what lies above an eye is skin
    for share in (0.66, 0.78, 0.86):                            # a dark eyebrow first, then a fair one
        dark = over & (light < share * skin)
        pad = np.pad(dark.astype(float), 2, mode="edge")        # thin things (lashes, the crease) are rubbed out
        mean = sum(pad[i:i + dark.shape[0], j:j + dark.shape[1]] for i in range(5) for j in range(5)) / 25
        best = None
        for patch in _blobs(mean > 0.72):
            if np.ptp(patch[:, 1]) * step < 0.35:
                continue
            cols, low, size = [], [], 0
            for k in np.unique(patch[:, 1]):
                run = np.sort(patch[patch[:, 1] == k, 0])
                ends = np.where(np.diff(run) > 1)[0]
                thick = (ends[0] + 1 if len(ends) else len(run)) * step
                if thick < 0.45:                                # (thicker: hair that hangs beside the eye)
                    cols.append(k)
                    low.append(hh[run[0]])
                    size += thick
            if (np.array(cols) * step > 0.2).sum() * step > 0.4 and (best is None or size > best[2]):        # (lashes make a thinner patch)
                best = np.array(cols), np.array(low) - 3 * step, size     # (the rubbing took a little off)
        if best is not None:
            break
    if best is None:
        return None
    cols, low = best[:2]
    low = np.array([np.median(low[max(0, i - 4):i + 5]) for i in range(len(low))])
    return np.interp(np.linspace(0, 1, 25), ss[cols], low)


def eye_edges(eye, pic):
    """How high and how low the eye itself is seen along the opening (the edges of its white), at s = 0..1 in 25 steps,
    in eye widths above the eye's axis; None when no white is seen"""
    colour, depth, lo, cell = pic["colour"], pic["depth"], pic["lo"], pic["cell"]
    rows, res = depth.shape
    ss, hh = np.linspace(0, 1, 81), np.arange(-0.4, 0.6, 0.0125)
    G = eye.origin + (ss[None, :, None] * eye.a + hh[:, None, None] * eye.u) * eye.wide
    r, c = ((G[..., 2] - lo[2]) / cell).astype(int), ((G[..., 0] - lo[0]) / cell).astype(int)
    ok = (r >= 0) & (r < rows) & (c >= 0) & (c < res)
    C = colour[np.clip(r, 0, rows - 1), np.clip(c, 0, res - 1)]
    white = ok & (C.max(-1) - C.min(-1) < 0.19) & (C.min(-1) > 0.48)
    patches = [p for p in _blobs(white) if len(p) > 60]         # left and right of the iris
    if not patches:
        return None
    spots = np.concatenate(sorted(patches, key=len)[-3:])
    cols = np.unique(spots[:, 1])
    if np.ptp(ss[cols]) < 0.4:
        return None
    high = np.array([hh[spots[spots[:, 1] == k, 0].max()] for k in cols])
    low = np.array([hh[spots[spots[:, 1] == k, 0].min()] for k in cols])

    def outer(heights):
        # the curve over the tops: the iris between the two white parts must not make a dip
        hull = []
        for q in zip(ss[cols], heights):
            while len(hull) > 1 and ((hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1])
                                     - (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0])) >= 0:
                hull.pop()
            hull.append(q)
        return np.interp(ss[cols], [q[0] for q in hull], [q[1] for q in hull])
    high, low = outer(high), -outer(-low)
    at = np.linspace(0, 1, 25)
    inside = (at >= ss[cols[0]]) & (at <= ss[cols[-1]])
    return np.where(inside, np.interp(at, ss[cols], high), np.nan), np.where(inside, np.interp(at, ss[cols], low), np.nan)


def guides(obj, eyes, pic=None):
    """What the page needs to warn while the lines are drawn: for each eye the eyebrow's lower edge and the upper and
    lower edge of the eye that is seen, as points on the face (None: not found)"""
    if pic is None:
        low = min(min(p[2] for p in [e["inner"], e["outer"]] + e["lower"]) for e in eyes.values())
        wide = max(np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values())
        pic = face_picture(obj, low - 2.5 * wide, 400)
    out = {}
    for side, e in eyes.items():
        eye = Eye(e)

        def points(heights):
            line = []
            for s, h in zip(np.linspace(0, 1, 25), heights):
                if not np.isfinite(h):
                    continue
                p = eye.origin + (s * eye.a + h * eye.u) * eye.wide
                r, c = int((p[2] - pic["lo"][2]) / pic["cell"]), int((p[0] - pic["lo"][0]) / pic["cell"])
                if 0 <= r < pic["rows"] and 0 <= c < pic["res"] and np.isfinite(pic["depth"][r, c]):
                    p[1] = pic["depth"][r, c]
                line.append([float(v) for v in p])
            return line
        brow, edges = brow_edge(eye, pic), eye_edges(eye, pic)
        out[side] = {"brow": None if brow is None else points(brow),
                     "high": None if edges is None else points(edges[0]), "low": None if edges is None else points(edges[1])}
    return out


def skin_reach(eye, pic):
    """What lies above the lid edge, along the eye, read from the head's picture: how thick the painted lashes and
    liner are (they come down in one piece), and how far up the skin goes before the eyebrow (it stretches).
    Returns (s values, band at each, reach at each), in eye widths above the edge."""
    colour, depth, lo, cell = pic["colour"], pic["depth"], pic["lo"], pic["cell"]
    rows, res = depth.shape

    def look(s, h):
        p = eye.origin + (s * eye.a + h * eye.u) * eye.wide
        r, c = int((p[2] - lo[2]) / cell), int((p[0] - lo[0]) / cell)
        if not (0 <= r < rows and 0 <= c < res) or not np.isfinite(depth[r, c]):
            return None
        front = ((np.array([p[0], depth[r, c], p[2]]) - eye.origin) @ eye.f) / eye.wide
        if front > 0.3:
            return None                         # hair in front of the face
        return colour[r, c]
    ss = np.linspace(0.1, 0.9, 9)
    zu, zl = eye.lids(ss)
    under = [look(s, l - k) for s, l in zip(ss, zl) for k in (0.12, 0.18, 0.24)]
    under = [c for c in under if c is not None]
    band, reach = np.full(len(ss), np.nan), np.full(len(ss), np.nan)
    if len(under) >= 5:
        skin = np.median(np.array(under), 0)
        step = max(0.01, cell / eye.wide)
        for i, (s, u) in enumerate(zip(ss, zu)):
            h = 0.01
            while h < 0.4:                      # the dark line just above the edge
                c = look(s, u + h)
                if c is None or np.abs(c - skin).sum() < 0.40:
                    break
                h += step
            if c is None or h >= 0.4:
                continue
            band[i] = h
            while h < REACH + 0.3:              # the skin above it, up to the eyebrow
                c = look(s, u + h)
                if c is None or np.abs(c - skin).sum() >= 0.40:
                    break
                h += step
            if c is not None:
                reach[i] = h
    band = np.where(np.isfinite(band), band, np.nanmedian(band) if np.isfinite(band).any() else 0.06)
    reach = np.where(np.isfinite(reach), reach, np.nanmedian(reach) if np.isfinite(reach).any() else 0.35)
    even = lambda v: np.convolve(np.pad(v, 2, mode="edge"), [0.1, 0.25, 0.3, 0.25, 0.1], mode="valid")
    band = np.clip(even(band) + 0.02, 0.06, 0.30)
    reach = np.maximum(even(reach) - 0.03, band + 0.20)       # always some skin to stretch, even into the eyebrow
    # the eyebrow is a wall: the lid's skin stretches below it and never takes it along
    brow = brow_edge(eye, pic) if eye.brow is None else eye.brow
    if brow is not None:
        room = np.maximum(np.interp(ss, np.linspace(0, 1, 25), brow) - zu - BROW_GAP, 0.05)
        reach = np.minimum(np.maximum(reach, np.minimum(room, 0.5)), room)
        band = np.minimum(band, 0.4 * reach)
    if os.environ.get("BLINK_DEBUG"):
        print("BAND", np.round(band, 2), "REACH", np.round(reach, 2), flush=True)
    return ss, band, reach


def refine(obj, eyes):
    """Low-detail faces: the skin round the eyes gets more points, so the lid has something to bend with"""
    _, M = _world(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    changed = False
    for eye in (Eye(e) for e in eyes.values()):
        limit = eye.wide / 20
        for _ in range(3):
            bm.verts.ensure_lookup_table()
            co = np.array([v.co[:] for v in bm.verts]) @ M[:3, :3].T + M[:3, 3]
            nf = np.array([v.normal[:] for v in bm.verts]) @ M[:3, :3].T @ eye.f
            near = _region(eye, eye.to(co), nf)
            edges = [e for e in bm.edges if near[e.verts[0].index] and near[e.verts[1].index]
                     and np.linalg.norm(co[e.verts[0].index] - co[e.verts[1].index]) > limit]
            if not edges:
                break
            done = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
            faces = list({f for g in done["geom"] if isinstance(g, bmesh.types.BMVert) for f in g.link_faces if len(f.verts) > 3})
            if faces:
                bmesh.ops.triangulate(bm, faces=faces)
            bm.normal_update()
            changed = True
    if changed:
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()
    return changed


def blink_moves(obj, eye_points, pic=None):
    """How far every point of the model moves (in the model's own space) when this eye closes.
    The open eye is pressed flat onto the lower lid, the lid edge above it comes down in one piece with its lashes,
    and the skin from there up to the eyebrow stretches."""
    eye = Eye(eye_points)
    V, M = _world(obj)
    me = obj.data
    N = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("normal", N)
    N = N.reshape(-1, 3) @ M[:3, :3].T
    Q = eye.to(V)
    near = np.where(_region(eye, Q, N @ eye.f))[0]
    moves = np.zeros((len(V), 3))
    if len(near) == 0:
        return moves, 0
    own = _face_points(obj, eye, Q, near)
    s, h, d = Q[near, 0], Q[near, 1], Q[near, 2]
    zu, zl = eye.lids(s)
    gap = zu - zl
    # the eye's own surface inside the opening, as one smooth cap (the outline's points always count)
    opening = ((s > 0.05) & (s < 0.95) & (h > zl + 0.1 * gap) & (h < zu - 0.1 * gap) & (np.abs(d - np.median(eye.points[:, 2])) < 0.3)
               & (N[near] @ eye.f > 0))
    P = np.vstack([np.stack([s[opening], h[opening], d[opening]], 1), np.repeat(eye.points, 4, 0)])
    terms = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], -1)
    cap = np.linalg.lstsq(terms(P[:, 0], P[:, 1]), P[:, 2], rcond=None)[0]
    ball = lambda a, b: terms(np.clip(a, 0, 1), b) @ cap
    apart = opening.sum() > 20 and (opening & ~own).sum() > 0.5 * opening.sum()     # the eyeball is a piece of its own
    if pic is not None:
        ss, bb, rr = skin_reach(eye, pic)
        band, reach = np.interp(s, ss, bb), np.interp(s, ss, rr)
    else:
        band, reach = np.full(len(s), BAND), np.full(len(s), 0.35)
    inside = (s > 0) & (s < 1) & own
    drop = gap * (1 - SQUASH)                                   # how far the lid edge comes down here
    above = h - zu
    new_h = h.copy()
    eyeball = inside & (h > zl) & (h < zu)
    if not apart:
        new_h[eyeball] = (zl + (h - zl) * SQUASH)[eyeball]
    lid = inside & (above >= 0) & (above < reach)
    weight = np.where(above < band, 1.0, 1 - _smooth((above - band) / np.maximum(reach - band, 1e-6)))
    new_h[lid] = (h - drop * weight)[lid]
    if apart:
        # the lid's own rim, just under its edge and in front of the eyeball, comes down with it
        rim = eyeball & (h > zu - 0.25 * gap) & (d > ball(s, h) + 0.01)
        new_h[rim] = (h - drop)[rim]
        lid |= rim
        weight = np.where(rim, 1.0, weight)
    moved = new_h != h
    new_d = d + ball(s, np.clip(new_h, zl, zu)) - ball(s, np.clip(h, zl, zu))
    if apart:
        new_d = new_d + PUSH * weight * _smooth(gap / 0.06) * lid
    new_d = np.where(moved, new_d, d)
    world = ((new_h - h)[:, None] * eye.u + (new_d - d)[:, None] * eye.f) * eye.wide
    moves[near] = world @ np.linalg.inv(M[:3, :3]).T
    return moves, int(moved.sum())


def snap_eyes(obj, eyes):
    """The outline's points are put on the face: a point the user dragged keeps its place as seen from the front and
    gets the depth of the surface there (the one nearest to where the point was, so not a strand of hair in front)"""
    V, _ = _world(obj)
    points = np.array([p for e in eyes.values() for p in [e["inner"], e["outer"]] + e["upper"] + e["lower"]], float)
    wide = max(np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values())
    tri = L.triangles(obj)
    lo, hi = points.min(0) - wide, points.max(0) + wide
    inbox = (V[:, 0] > lo[0]) & (V[:, 0] < hi[0]) & (V[:, 2] > lo[2]) & (V[:, 2] < hi[2])
    tri = tri[inbox[tri].all(1)]
    if len(tri) == 0:
        return eyes
    used = np.unique(tri)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    tree = BVHTree.FromPolygons(V[used].tolist(), remap[tri].tolist())

    def on_face(p):
        best, start = None, p[1] - 3 * wide
        for _ in range(8):
            loc, normal, index, dist = tree.ray_cast(Vector((p[0], start, p[2])), Vector((0, 1, 0)))
            if loc is None:
                break
            if normal.y < 0 and (best is None or abs(loc.y - p[1]) < abs(best - p[1])):
                best = loc.y
            start = loc.y + 1e-5
        return [p[0], best if best is not None and abs(best - p[1]) < 0.5 * wide else p[1], p[2]]
    return {side: dict({"inner": on_face(e["inner"]), "outer": on_face(e["outer"]),
                        "upper": [on_face(p) for p in e["upper"]], "lower": [on_face(p) for p in e["lower"]]},
                       **({k: e[k] for k in ("top", "bottom", "brow") if e.get(k)})) for side, e in eyes.items()}


def add_blink(obj, eyes):
    """Puts EyeBlink_L and EyeBlink_R on the object. Returns how many points each one moves."""
    eyes = snap_eyes(obj, eyes)
    refine(obj, eyes)
    me = obj.data
    V, _ = _world(obj)
    low = min(min(p[2] for p in [e["inner"], e["outer"]] + e["lower"]) for e in eyes.values())
    wide = max(np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values())
    pic = face_picture(obj, low - 2.5 * wide, 400)          # the face from the cheeks up: where the eyebrows are
    if not me.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)
    base = L.coords(obj)
    moved = {}
    for side in ("L", "R"):
        if side not in eyes:
            continue
        old = me.shape_keys.key_blocks.get(NAMES[side])
        if old is not None:
            obj.shape_key_remove(old)
        moves, count = blink_moves(obj, eyes[side], pic)
        key = obj.shape_key_add(name=NAMES[side], from_mix=False)
        key.data.foreach_set("co", (base + moves).astype(np.float32).ravel())
        key.value = 0.0
        moved[side] = count
    me.update()
    return moved
