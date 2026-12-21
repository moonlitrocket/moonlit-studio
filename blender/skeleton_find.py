# Moonlit Studio, skeleton step: finds every joint of a character from the shape of its surface alone.
# Nothing is copied from another skeleton: the bones are the studio's own template (the list in TEMPLATE below),
# and every joint is measured on the model:
#   legs    the crotch is where the two legs become one body; hip, knee and ankle sit on the middle line of each leg
#   arms    the armpit is where the arm joins the chest; the wrist is the thinnest place before the hand;
#           the elbow sits on the arm's middle line between them
#   neck    the thinnest place under the head
#   fingers past the knuckles a hand falls apart into separate fingers: each one's middle line gives its joints
# The character must stand upright (Z up) with its arms out to the sides (A-pose or T-pose).
#
# blender -b --factory-startup --python skeleton_find.py -- <model.glb> <skeleton.json>
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

model_path, out_path = sys.argv[sys.argv.index("--") + 1:][:2]
FINGERS = ("index", "middle", "ring", "pinky")
notes = []                      # what could not be measured and was put by rule of thumb

L.step("Reading the character")
bpy.ops.wm.read_factory_settings(use_empty=True)
obj = L.one_mesh([o for o in L.import_file(model_path) if o.type == "MESH"], "Character")
V = L.coords(obj)
F = L.triangles(obj)
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
z0 = float(V[:, 2].min())
H = float(V[:, 2].max() - z0)


def groups(values, gap):
    """Sorted numbers split where two neighbours are further apart than gap: a list of (low, high)"""
    if len(values) == 0:
        return []
    v = np.sort(values)
    cut = np.nonzero(np.diff(v) > gap)[0]
    lows = np.concatenate([[v[0]], v[cut + 1]])
    highs = np.concatenate([v[cut], [v[-1]]])
    return list(zip(lows.tolist(), highs.tolist()))


def slab(z, half=0.006):
    return V[np.abs(V[:, 2] - z) < half * H]


def body_part(z, x):
    """The piece of the body's cross-section at height z that holds x (or is nearest to it): its points"""
    pts = slab(z)
    best, far = None, 1e9
    for lo, hi in groups(pts[:, 0], 0.01 * H):
        d = 0.0 if lo <= x <= hi else min(abs(x - lo), abs(x - hi))
        if d < far:
            best, far = (lo, hi), d
    if best is None:
        return pts
    return pts[(pts[:, 0] >= best[0]) & (pts[:, 0] <= best[1])]


def middle(pts):
    return (pts.min(0) + pts.max(0)) / 2


# ------------------------------------------------------------------------------------------------ body and legs
L.step("Measuring the body and legs")
chest = slab(z0 + 0.6 * H)
wide = max(groups(chest[:, 0], 0.01 * H), key=lambda g: g[1] - g[0])
cx = (wide[0] + wide[1]) / 2
# the crotch: going up, the first height where the body is one piece across the middle
crotch = None
for z in np.arange(z0 + 0.3 * H, z0 + 0.62 * H, 0.004 * H):
    pts = slab(z, 0.004)
    if any(lo < cx - 0.012 * H and hi > cx + 0.012 * H for lo, hi in groups(pts[:, 0], 0.008 * H)):
        crotch = z
        break
if crotch is None or not (z0 + 0.42 * H <= crotch <= z0 + 0.53 * H):
    notes.append("crotch")              # thighs that touch, a skirt, a long coat: the usual height instead
    crotch = z0 + 0.47 * H if crotch is None else float(np.clip(crotch, z0 + 0.42 * H, z0 + 0.53 * H))
hip_z = crotch + 0.065 * H
ankle_z = z0 + 0.045 * H


def leg_middle(side, z):
    """The middle of one leg's cross-section (side: +1 the body's left, at +x)"""
    pts = slab(z)
    pts = pts[side * (pts[:, 0] - cx) > 0.004 * H]
    parts = groups(side * (pts[:, 0] - cx), 0.01 * H)
    if not parts:
        return None
    lo, hi = parts[0]                                   # the piece nearest the middle is the leg (a hand hangs outside it)
    own = pts[(side * (pts[:, 0] - cx) >= lo) & (side * (pts[:, 0] - cx) <= hi)]
    return middle(own)


def leg_width(side, z):
    pts = slab(z)
    pts = side * (pts[pts[:, 0] * side > cx * side + 0.004 * H][:, 0] - cx)
    parts = groups(pts, 0.01 * H)
    return parts[0][1] - parts[0][0] if parts else 1e9


joints, tails = {}, {}
legs_y = []
for side, tag in ((1, "l"), (-1, "r")):
    # the knee: where the leg is narrowest between the thigh and the calf
    span = hip_z - ankle_z
    tries = np.arange(ankle_z + 0.44 * span, ankle_z + 0.62 * span, 0.006 * H)
    knee_z = float(tries[int(np.argmin([leg_width(side, z) for z in tries]))])
    top = leg_middle(side, crotch - 0.05 * H)
    knee = leg_middle(side, knee_z)
    shin = leg_middle(side, z0 + 0.1 * H)
    if top is None or knee is None or shin is None:
        L.fail("The legs could not be measured. The character must stand upright on its feet.")
    joints["thigh_" + tag] = [cx + 0.8 * (top[0] - cx), top[1], hip_z]      # the hip joint lies inside the thigh's middle
    joints["calf_" + tag] = [knee[0], knee[1], knee_z]
    joints["foot_" + tag] = [shin[0], shin[1], ankle_z]
    legs_y.append(top[1])
    foot = V[(V[:, 2] < z0 + 0.035 * H) & (side * (V[:, 0] - cx) > 0) & (np.abs(V[:, 0] - shin[0]) < 0.09 * H)]
    front = foot[:, 1].min() if shin[1] - foot[:, 1].min() > foot[:, 1].max() - shin[1] else foot[:, 1].max()
    joints["ball_" + tag] = [shin[0], shin[1] + 0.62 * (front - shin[1]), z0 + 0.012 * H]
    tails["ball_" + tag] = [shin[0], front, z0 + 0.012 * H]
joints["pelvis"] = [cx, float(np.mean(legs_y)), hip_z + 0.025 * H]

# ------------------------------------------------------------------------------------------------ neck and head
L.step("Measuring the neck")
neck = L.find_neck(V, F)
if neck.get("found") != "head":
    notes.append("neck")
    neck = {"x": cx, "y": joints["pelvis"][1], "z": z0 + 0.86 * H}
joints["neck_01"] = [neck["x"], neck["y"], neck["z"] - 0.02 * H]
joints["head"] = [neck["x"], neck["y"], neck["z"] + 0.035 * H]
tails["head"] = [neck["x"], neck["y"], z0 + H]

# ------------------------------------------------------------------------------------------------ arms
L.step("Measuring the arms")


def components(index, edges):
    """Which of these points hang together through the surface: a label per point (the lowest index of its piece)"""
    where = np.full(len(V), -1, np.int64)
    where[index] = np.arange(len(index))
    a, b = where[edges[:, 0]], where[edges[:, 1]]
    keep = (a >= 0) & (b >= 0)
    a, b = a[keep], b[keep]
    label = np.arange(len(index))
    while True:
        new = label.copy()
        np.minimum.at(new, a, label[b])
        np.minimum.at(new, b, label[a])
        new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def walk(points, start, axis, length, count):
    """The middle line of a tube: its points cut into slices along axis; per slice (how far, middle, thickness)"""
    t = (points - start) @ axis
    out = []
    for k in range(count):
        lo, hi = length * k / count, length * (k + 1) / count
        own = points[(t >= lo) & (t < hi)]
        if len(own) < 12:
            continue
        mid = middle(own - np.outer((own - start) @ axis, axis)) + axis * (lo + hi) / 2
        # the slice's middle, measured across the tube only
        across = own - start - np.outer((own - start) @ axis, axis)
        centre = middle(across)
        # the thickness is that of the outline (how far out the surface lies, all the way round), so it does not matter
        # where the model has many points and where few
        a = across - centre
        e1 = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        turn = np.arctan2(a @ np.cross(axis, e1), a @ e1)
        part = np.clip(((turn + np.pi) / (2 * np.pi) * 16).astype(int), 0, 15)
        rim = np.zeros(16)
        np.maximum.at(rim, part, np.linalg.norm(a, axis=1))
        if (rim > 0).sum() < 10:
            continue
        thick = float(rim[rim > 0].mean())
        out.append(((lo + hi) / 2, start + axis * (lo + hi) / 2 + centre, thick))
    return out


hands = {}
for side, tag in ((1, "l"), (-1, "r")):
    upper = V[V[:, 2] > crotch]
    tip = upper[np.argmax(side * (upper[:, 0] - cx))]
    if side * (tip[0] - cx) < 0.2 * H:
        L.fail("The arms were not found out to the sides. The character must stand in an A-pose or a T-pose.")
    # the armpit: going up the chest, where the body suddenly reaches out into the arm
    reach, armpit = [], None
    for z in np.arange(crotch + 0.12 * H, neck["z"], 0.005 * H):
        part = body_part(z, cx)
        out = float((side * (part[:, 0] - cx)).max())
        if len(reach) >= 6 and out > 1.3 * float(np.median(reach[-12:])):
            armpit = z
            break
        reach.append(out)
    if armpit is None:
        notes.append("armpit_" + tag)
        armpit = neck["z"] - 0.13 * H
        reach = reach[:max(1, len(reach) - 10)]
    half = float(np.median(reach[-6:]))                 # the chest's half width just under the armpit
    chest_y = float(middle(body_part(armpit - 0.02 * H, cx))[1])
    shoulder = np.array([cx + side * (half + 0.015 * H), chest_y, armpit + 0.05 * H])
    long = float(np.linalg.norm(tip - shoulder))
    axis = (tip - shoulder) / long
    t = (V - shoulder) @ axis
    off = np.linalg.norm(V - shoulder - np.outer(t, axis), axis=1)
    arm = V[(t > 0.08 * long) & (off < 0.09 * H) & (side * (V[:, 0] - cx) > half)]
    line = walk(arm, shoulder, axis, long, 60)
    # the wrist: the last thin place of the arm before the hand widens (the fingers further out can be thinner still)
    far = [s for s in line if 0.72 * long < s[0] < 0.95 * long]
    widest = max(far, key=lambda s: s[2])[0] if far else 0.9 * long
    outer = [s for s in line if 0.5 * long < s[0] < widest]
    if len(outer) < 5:
        L.fail("An arm could not be measured. The character must stand in an A-pose or a T-pose.")
    thin = np.array([s[2] for s in outer])
    thin = np.array([np.median(thin[max(0, i - 1):i + 2]) for i in range(len(thin))])       # (one odd slice does not count)
    wrist_at, wrist, wrist_thick = outer[int(np.nonzero(thin <= 1.05 * thin.min())[0][-1])]
    mid_at = 0.54 * wrist_at
    elbow = min(line, key=lambda s: abs(s[0] - mid_at))[1]
    near = [s for s in line if 0.1 * long < s[0] < 0.2 * long]
    if near:
        shoulder[1] = near[0][1][1]                     # front to back, the arm's own middle
    joints["upperarm_" + tag] = shoulder.tolist()
    joints["lowerarm_" + tag] = elbow.tolist()
    joints["hand_" + tag] = wrist.tolist()
    joints["clavicle_" + tag] = [cx + side * 0.015 * H, float(shoulder[1]), float(shoulder[2] + 0.015 * H)]
    hands[tag] = (side, wrist, wrist - elbow, wrist_thick)

# the spine: from the pelvis up to the neck, on the chest's own middle line front to back
low, top = np.array(joints["pelvis"]), np.array(joints["neck_01"])
for name, share in (("spine_01", 0.15), ("spine_02", 0.42), ("spine_03", 0.72)):
    p = low + share * (top - low)
    part = body_part(p[2], cx)
    part = part[np.abs(part[:, 0] - cx) < 0.08 * H]
    if len(part) > 20:
        p[1] = 0.5 * p[1] + 0.5 * float(middle(part)[1])
    joints[name] = p.tolist()

# ------------------------------------------------------------------------------------------------ hands
L.step("Measuring the fingers")


def centre_line(points, start, axis):
    """A finger's middle line from its root to its tip: a list of points"""
    t = (points - start) @ axis
    lo, hi = float(t.min()), float(t.max())
    out = []
    for k in range(10):
        own = points[(t >= lo + (hi - lo) * k / 10) & (t <= lo + (hi - lo) * (k + 1) / 10)]
        if len(own) >= 4:
            out.append(own.mean(0))
    tip = points[np.argmax(t)]
    return out + [tip]


def along(line, share):
    """The point this share of the way along a bent line"""
    line = np.array(line)
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    total = steps.sum()
    if total < 1e-9:
        return line[0]
    reach = np.concatenate([[0], np.cumsum(steps)])
    return np.array([np.interp(share * total, reach, line[:, i]) for i in range(3)])


finger_bones = 0
for tag, (side, wrist, forearm, wrist_thick) in hands.items():
    forearm = forearm / np.linalg.norm(forearm)
    near = np.nonzero((np.linalg.norm(V - wrist, axis=1) < 0.16 * H) & ((V - wrist) @ forearm > 0))[0]
    if len(near) < 200:
        notes.append("hand_" + tag)
        continue
    # only what hangs on the arm (a hand resting by the thigh must not take the thigh along)
    label = components(near, E)
    roots = [l for l in np.unique(label) if np.linalg.norm(V[near[label == l]] - wrist, axis=1).min() < 3 * wrist_thick]
    near = near[np.isin(label, roots)]
    P = V[near]
    mid, axes, spread = L._axes(P)
    d = axes[0] if axes[0] @ (mid - wrist) > 0 else -axes[0]            # from the wrist to the fingertips
    n = axes[2]                                                         # through the palm
    s = np.cross(n, d)                                                  # across the knuckles
    u, w = (P - wrist) @ d, (P - wrist) @ s
    long = float(u.max())
    # past the knuckles the hand falls apart into fingers: the lowest cut that gives four long pieces
    found = None
    for cut in np.linspace(0.38, 0.72, 12) * long:
        idx = near[u > cut]
        if len(idx) < 60:
            continue
        lab = components(idx, E)
        pieces = []
        for l in np.unique(lab):
            own = idx[lab == l]
            if len(own) >= 30 and float(((V[own] - wrist) @ d).max()) - cut > 0.12 * long:
                pieces.append(own)
        if len(pieces) >= 4:
            found = (cut, pieces)
            break
    thumb = None
    if found is None:
        # fingers grown together (a mitten, a glove): four even strips across the hand
        notes.append("fingers_" + tag)
        cut = 0.5 * long
        far = u > 0.55 * long
        lo, hi = float(w[far].min()), float(w[far].max())
        pieces = [near[(u > cut) & (w >= lo + (hi - lo) * k / 4) & (w <= lo + (hi - lo) * (k + 1) / 4)] for k in range(4)]
        pieces = [p for p in pieces if len(p) >= 10]
        if len(pieces) < 4:
            notes.append("hand_" + tag)
            continue
    else:
        cut, pieces = found
        if len(pieces) > 4:
            # the thumb came apart as well: of the two outermost pieces, the one that leans away from the fingers most
            pieces.sort(key=lambda own: float(((V[own] - wrist) @ s).mean()))
            lean = []
            for own in (pieces[0], pieces[-1]):
                a = L._axes(V[own])[1][0]
                lean.append(abs(float(a @ d)))
            thumb = pieces.pop(0 if lean[0] < lean[1] else -1)
            pieces = sorted(pieces, key=len, reverse=True)[:4]
    pieces.sort(key=lambda own: float(((V[own] - wrist) @ s).mean()))
    lows = [float(((V[own] - wrist) @ s).min()) for own in pieces]
    highs = [float(((V[own] - wrist) @ s).max()) for own in pieces]
    palm_lo, palm_hi = min(lows), max(highs)
    if thumb is None:
        # the thumb: what sticks out past the side of the palm, below the fingers
        rest = (u > 0.12 * long) & (u < cut + 0.25 * long) & ~np.isin(near, np.concatenate(pieces))
        out_lo, out_hi = rest & (w < palm_lo - 0.02 * long), rest & (w > palm_hi + 0.02 * long)
        pick = out_lo if out_lo.sum() >= out_hi.sum() else out_hi
        if pick.sum() >= 20:
            thumb = near[pick]
    if thumb is not None and float(((V[thumb] - wrist) @ s).mean()) > (palm_lo + palm_hi) / 2:
        pieces.reverse()                                # the index finger is the one next to the thumb
    elif thumb is None:
        notes.append("thumb_" + tag)
    for name, own in zip(FINGERS, pieces):
        Q = V[own]
        a = L._axes(Q)[1][0]
        if a @ (Q.mean(0) - wrist) < 0:
            a = -a
        line = centre_line(Q, Q.mean(0), a)
        reach = float(np.linalg.norm(np.diff(np.array(line), axis=0), axis=1).sum())
        first = np.array(line[1]) - np.array(line[0])
        first /= max(float(np.linalg.norm(first)), 1e-9)
        out = np.array(line[0]) - wrist                                 # a bent finger points past its knuckle: the wrist
        first = first + 1.5 * out / max(float(np.linalg.norm(out)), 1e-9)       # says better where the knuckle lies
        first /= max(float(np.linalg.norm(first)), 1e-9)
        knuckle = np.array(line[0]) - first * 0.3 * reach               # the knuckle lies inside the palm, under the web
        line = [knuckle] + line
        joints["%s_metacarpal_%s" % (name, tag)] = (wrist + 0.3 * (knuckle - wrist)).tolist()
        joints["%s_01_%s" % (name, tag)] = knuckle.tolist()
        joints["%s_02_%s" % (name, tag)] = along(line, 0.45).tolist()
        joints["%s_03_%s" % (name, tag)] = along(line, 0.72).tolist()
        tails["%s_03_%s" % (name, tag)] = np.array(line[-1]).tolist()
        finger_bones += 4
    if thumb is not None:
        Q = V[thumb]
        to_thumb = Q.mean(0) - wrist
        root = wrist + 0.22 * to_thumb
        a = to_thumb / np.linalg.norm(to_thumb)
        line = [root] + centre_line(Q, Q.mean(0), a)
        joints["thumb_01_" + tag] = root.tolist()
        joints["thumb_02_" + tag] = along(line, 0.5).tolist()
        joints["thumb_03_" + tag] = along(line, 0.76).tolist()
        tails["thumb_03_" + tag] = np.array(line[-1]).tolist()
        finger_bones += 3

# ------------------------------------------------------------------------------------------------ the template
TEMPLATE = [("pelvis", None), ("spine_01", "pelvis"), ("spine_02", "spine_01"), ("spine_03", "spine_02"),
            ("neck_01", "spine_03"), ("head", "neck_01")]
for tag in ("l", "r"):
    TEMPLATE += [("clavicle_" + tag, "spine_03"), ("upperarm_" + tag, "clavicle_" + tag), ("lowerarm_" + tag, "upperarm_" + tag),
                 ("hand_" + tag, "lowerarm_" + tag)]
    for name in FINGERS:
        TEMPLATE += [("%s_metacarpal_%s" % (name, tag), "hand_" + tag), ("%s_01_%s" % (name, tag), "%s_metacarpal_%s" % (name, tag)),
                     ("%s_02_%s" % (name, tag), "%s_01_%s" % (name, tag)), ("%s_03_%s" % (name, tag), "%s_02_%s" % (name, tag))]
    TEMPLATE += [("thumb_01_" + tag, "hand_" + tag), ("thumb_02_" + tag, "thumb_01_" + tag), ("thumb_03_" + tag, "thumb_02_" + tag)]
    TEMPLATE += [("thigh_" + tag, "pelvis"), ("calf_" + tag, "thigh_" + tag), ("foot_" + tag, "calf_" + tag), ("ball_" + tag, "foot_" + tag)]
bones = []
for name, parent in TEMPLATE:
    if name not in joints:
        continue                                        # a hand whose fingers were not found has no finger bones
    bone = {"name": name, "parent": parent, "head": [round(float(v), 5) for v in joints[name]]}
    if name in tails:
        bone["tail"] = [round(float(v), 5) for v in tails[name]]
    bones.append(bone)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"bones": bones, "advanced": True}, f)
print("RESULT " + json.dumps({"bones": len(bones), "finger_bones": finger_bones, "notes": notes}), flush=True)
