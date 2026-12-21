# Moonlit Studio, clothes step: which piece of clothing lies over which.
#
# Every fit only knows the skin, so two tight pieces would lie equally far from it and cross. Here one piece is lifted
# over the ones below it: wherever the pieces overlap, the upper one is moved away from the skin until it clears the top
# of the lower one. Both its sides move together, and the lift runs out softly where the lower piece ends.
# Everything is done in the start pose; the clothes keep their bone weights.
#
# Used by fit.py, and by itself to put a piece that is worn already on top:
#   blender -b <clothed.blend> --python layers.py -- <object name> <out.glb> <out.blend>
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

ARM = ("clavicle", "upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")


def pieces():
    """The clothes the character wears, the top one first"""
    every = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Clothes")]
    return sorted(every, key=lambda o: (layer(o), int(o.name[7:] or 0)), reverse=True)


def layer(o):
    return int(o.get("layer", int(o.name[7:] or 0)))            # (pieces from before the layers: in the order they were put on)


def listed():
    return [{"id": o.name, "name": str(o.get("title", ""))} for o in pieces()]


def _world(o):
    M = np.array(o.matrix_world)
    return L.coords(o) @ M[:3, :3].T + M[:3, 3], M


def _tris(o):
    o.data.calc_loop_triangles()
    t = np.empty(len(o.data.loop_triangles) * 3, np.int64)
    o.data.loop_triangles.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def _tree(V, tris):
    used, flat = np.unique(tris, return_inverse=True)
    return BVHTree.FromPolygons(V[used].tolist(), flat.reshape(-1, 3).tolist())


def _parts(o):
    """0 the trunk and the legs, 1 the left arm, 2 the right arm, 3 the head: what every point mostly belongs to. A shirt's hem
    hangs beside the hand, but it has to be lifted away from the hip."""
    kind = {}
    for g in o.vertex_groups:
        arm = g.name.startswith(ARM) and not g.name.startswith("clavicle")
        kind[g.index] = 1 if arm and g.name.endswith("_l") else 2 if arm else 3 if g.name == "head" else 0
    out = np.zeros(len(o.data.vertices), np.int8)
    for v in o.data.vertices:
        best, most = 0, 0.0
        for g in v.groups:
            if g.weight > most:
                best, most = kind.get(g.group, 0), g.weight
        out[v.index] = best
    return out


def lift(upper, lowers, body):
    """Moves one piece over the others. Gives back how many of its points moved, and how far at most (in body heights)"""
    if not lowers:
        return 0, 0.0
    S, _ = _world(body)
    height = float(S[:, 2].max() - S[:, 2].min())
    GAP, MOST, cell = 0.0022 * height, 0.06 * height, 0.006 * height
    U, Mu = _world(upper)
    below = []
    low, high = U.min(0) - 0.08 * height, U.max(0) + 0.08 * height
    for o in lowers:
        V, _ = _world(o)
        t = _tris(o)
        t = t[((V > low) & (V < high)).all(1)[t].any(1)]
        if len(t):
            below.append(_tree(V, t))
    if not below:
        return 0, 0.0
    tris = _tris(body)
    tris = tris[((S > low) & (S < high)).all(1)[tris].all(1)]
    skin_part, own_part = _parts(body), _parts(upper)
    skins, normals = {}, {}
    whole = _tree(S, tris)
    n = np.cross(S[tris[:, 1]] - S[tris[:, 0]], S[tris[:, 2]] - S[tris[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    for k in np.unique(own_part):
        mine = skin_part[tris[:, 0]] == k
        if mine.sum() < 100:
            mine = np.ones(len(tris), bool)
        skins[int(k)], normals[int(k)] = _tree(S, tris[mine]), n[mine]

    def column(index, P):
        """For these points: the way out of the skin, and how far the piece has to go that way to clear the ones below"""
        way, need = np.zeros((len(P), 3)), np.zeros(len(P))
        for j, (p, k) in enumerate(zip(P.tolist(), own_part[index].tolist())):
            p = Vector(p)
            at, _, face, far = skins[k].find_nearest(p)
            out = Vector(normals[k][face].tolist())
            d = p - at
            if far > 0.004 * height and d.dot(out) > 0:         # (close to the skin its own direction says more)
                out = d.normalized()
            high_at = d.dot(out)
            top = None
            for tree in below:
                start, gone = at - out * (0.004 * height), -0.004 * height
                while gone < MOST:
                    hit = tree.ray_cast(start, out, MOST - gone)
                    if hit[0] is None:
                        break
                    gone += hit[3]
                    # only cloth that lies over this very spot: past the waist the way out soon meets the hip, under the arm a sleeve
                    if gone > 0.006 * height and whole.find_nearest(hit[0])[3] < 0.75 * gone:
                        break
                    top = gone if top is None else max(top, gone)
                    start = hit[0] + out * (1e-5 * height)
                    gone += 1e-5 * height
            way[j] = out
            if top is not None:
                need[j] = max(0.0, top + GAP - high_at)
        return way, need

    size = tuple(np.ceil((high - low) / cell).astype(int) + 1)

    def cell_of(P):
        at = np.clip(np.floor((P - low) / cell).astype(np.int64), 0, np.array(size) - 1)
        return np.ravel_multi_index(tuple(at.T), size)

    def spread(grid, reach, how):
        out = grid
        for axis in range(3):
            parts, total = [], 0.0
            for k in range(-reach, reach + 1):
                moved = np.roll(out, k, axis)
                if how == "max":
                    parts.append(moved)
                else:
                    w = np.exp(-0.5 * (k / (0.6 * reach)) ** 2)
                    parts.append(w * moved)
                    total += w
            out = np.max(parts, 0) if how == "max" else np.sum(parts, 0) / total
        return out

    start = U.copy()
    rng = np.random.default_rng(2)
    for turn in range(3):
        pick = rng.permutation(len(U))[:50000 if turn == 0 else 80000]
        if turn:                                                # later rounds only look where the pieces overlap
            pick = pick[field[cell_of(U[pick])] > 0]
        way, need = column(pick, U[pick])
        print("INFO over the other clothes: %.2f%% of the looked-at points too low, by up to %.4f" % (100 * float((need > 0.2 * GAP).mean()) if len(need) else 0, need.max() / height if len(need) else 0), flush=True)
        if not len(need) or (need > 0.2 * GAP).mean() < 0.0005:
            break
        grid = np.zeros(int(np.prod(size)))
        np.maximum.at(grid, cell_of(U[pick]), need)
        # the highest need round every spot, then eased; the same reach for both, so no spot gets less than it needs
        field = spread(spread(grid.reshape(size), 2, "max"), 2, "soft").ravel()
        amount = field[cell_of(U)]
        go = np.nonzero(amount > 1e-6 * height)[0]
        # between the cells the lift is read smoothly
        p = (U[go] - low) / cell - 0.5
        i0 = np.floor(p).astype(np.int64)
        f = p - i0
        value = np.zeros(len(go))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    at = np.clip(i0 + [dx, dy, dz], 0, np.array(size) - 1)
                    value += np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * np.abs(1 - dz - f[:, 2]) * field[np.ravel_multi_index(tuple(at.T), size)]
        # the way out, even over the same cells: single points must not go their own way
        sums = np.zeros((int(np.prod(size)), 3))
        keys = cell_of(U[pick])
        for c in range(3):
            sums[:, c] = spread(np.bincount(keys, weights=way[:, c], minlength=len(sums)).reshape(size), 2, "soft").ravel()
        ways = sums[cell_of(U[go])]
        long = np.linalg.norm(ways, axis=1, keepdims=True)
        U[go] += value[:, None] * ways / np.maximum(long, 1e-12)
        field = np.maximum(field, 1e-9)                         # (kept as the map of where to look again)
        field[spread((grid > 0).astype(float).reshape(size), 3, "max").ravel() == 0] = 0
        field = spread(field.reshape(size), 3, "max").ravel()
    move = np.linalg.norm(U - start, axis=1)
    inv = np.linalg.inv(Mu)
    L.set_coords(upper, U @ inv[:3, :3].T + inv[:3, 3])
    return int((move > 1e-5 * height).sum()), float(move.max() / height)


def solid(o):
    """A hat, glasses or a shoe keeps its shape: what lies under it is tucked in, it is never lifted itself"""
    return o.get("kind") in ("hat", "glasses", "shoe")


def tuck(lower, hard, body):
    """Puts the part of a lower piece that lies where a solid piece is (a trouser leg in a boot, hair under a hat) in under
    it. Out from the skin, the solid piece's inside wall is measured on a grid: that is how far from the skin the lower piece
    may lie there. Away from the solid piece that room grows as fast as the distance to it, so past its edge the lower piece
    comes out again softly (a trouser leg goes into the boot in a curve, not a step). Gives back how many points moved,
    and how far at most (in body heights)"""
    S, _ = _world(body)
    height = float(S[:, 2].max() - S[:, 2].min())
    GAP, REACH, cell = 0.0022 * height, 0.08 * height, 0.006 * height
    U, Mu = _world(lower)
    Q, _ = _world(hard)
    low, high = Q.min(0) - REACH, Q.max(0) + REACH
    near = np.nonzero(((U > low) & (U < high)).all(1))[0]
    if not len(near):
        return 0, 0.0
    skin = BVHTree.FromPolygons(S.tolist(), _tris(body).tolist())
    shell = _tree(Q, _tris(hard))
    size = tuple(np.ceil((high - low) / cell).astype(int) + 1)

    def cell_of(P):
        at = np.clip(np.floor((P - low) / cell).astype(np.int64), 0, np.array(size) - 1)
        return np.ravel_multi_index(tuple(at.T), size)

    def out_of_skin(points):
        """the nearest skin of every point, the way out there, and how far out the point is"""
        base, way, far = np.empty((len(points), 3)), np.zeros((len(points), 3)), np.zeros(len(points))
        for k, p in enumerate(points.tolist()):
            s, _, _, d = skin.find_nearest(Vector(p))
            base[k] = s
            if d > 1e-9:
                way[k], far[k] = (np.array(p) - np.array(s)) / d, d
        return base, way, far

    # the room under the solid piece, measured from a sample of the lower piece's points
    rng = np.random.default_rng(4)
    pick = near[rng.permutation(len(near))[:60000]]
    base, way, far = out_of_skin(U[pick])
    room = np.full(int(np.prod(size)), np.inf)
    for s, w, f, p in zip(base.tolist(), way.tolist(), far.tolist(), U[pick].tolist()):
        if f <= 0:
            continue
        hit = shell.ray_cast(Vector(s) + Vector(w) * (1e-5 * height), Vector(w), REACH)
        if hit[0] is not None:
            at = cell_of(np.array([p]))[0]
            room[at] = min(room[at], max((hit[0] - Vector(s)).length - 2 * GAP, 0.3 * GAP))
    if not np.isfinite(room).any():
        return 0, 0.0
    # away from the solid piece the room grows by the distance (one cell further: one cell more room)
    grid = room.reshape(size)
    for _ in range(int(REACH / cell)):
        for axis in range(3):
            for k in (-1, 1):
                moved = np.roll(grid, k, axis)
                edge = [slice(None)] * 3
                edge[axis] = 0 if k == 1 else -1
                moved[tuple(edge)] = np.inf                            # (nothing comes round from the other side)
                grid = np.minimum(grid, moved + cell)
    room = grid.ravel()
    go = near[room[cell_of(U[near])] < REACH]
    if not len(go):
        return 0, 0.0
    base, way, far = out_of_skin(U[go])
    # read smoothly between the cells
    p = (U[go] - low) / cell - 0.5
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    may = np.zeros(len(go))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                at = np.clip(i0 + [dx, dy, dz], 0, np.array(size) - 1)
                may += np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * np.abs(1 - dz - f[:, 2]) * np.minimum(room[np.ravel_multi_index(tuple(at.T), size)], REACH)
    inside = (far > may) & (far > 0)
    move = np.zeros_like(U)
    move[go[inside]] = way[inside] * (may[inside] - far[inside])[:, None]
    R = np.linalg.inv(Mu[:3, :3])
    L.set_coords(lower, L.coords(lower) + move @ R.T)
    size_moved = np.linalg.norm(move, axis=1)
    print("INFO tucked %d points of %s under %s, by up to %.4f" % (int(inside.sum()), lower.name, hard.name, size_moved.max() / height), flush=True)
    return int(inside.sum()), float(size_moved.max() / height)


def home(o, V=None):
    """The shape a piece has by itself, before it was lifted over others. With V: keeps that as its shape"""
    a = o.data.attributes.get("home")
    if V is None and a is not None and len(a.data) == len(o.data.vertices):
        out = np.empty(len(a.data) * 3, np.float32)
        a.data.foreach_get("vector", out)
        return out.reshape(-1, 3).astype(np.float64)
    if V is None:
        V = L.coords(o)
    if a is None or len(a.data) != len(o.data.vertices):
        if a is not None:
            o.data.attributes.remove(a)
        a = o.data.attributes.new("home", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", np.asarray(V, np.float32).ravel())
    return np.asarray(V, np.float64)


def arrange(body, order, fresh=False):
    """Lays the pieces over each other, the top one first in the list. Every piece starts from its own shape again, so the
    order can be changed as often as wanted; one that lies over the same pieces as before is left as it is (unless fresh). Gives back how many points were lifted, and how far at most"""
    moved, most, below = 0, 0.0, []
    for i, o in enumerate(reversed(order)):
        o["layer"] = i + 1
        over = " ".join(q.name for q in below)
        hard = [q for q in order[:len(order) - 1 - i] if solid(q)]     # the hats, glasses and shoes over this one
        tucked = " ".join(q.name for q in hard)
        if fresh or o.get("over") != over or o.get("tucked", "") != tucked:
            L.set_coords(o, home(o))
            a, b = (0, 0.0) if solid(o) else lift(o, below, body)
            for q in hard:
                c, d = tuck(o, q, body)
                a, b = a + c, max(b, d)
            moved, most, fresh = moved + a, max(most, b), True          # (what lies over this one has to follow)
            o["over"], o["tucked"] = over, tucked
        below.append(o)
    return moved, most


def wear(o, title, under, body):
    """A new piece: over everything that is worn already, or under it"""
    o["title"] = title
    others = [q for q in pieces() if q is not o]
    order = others + [o] if under else [o] + others
    stay = [q for q in order if q.get("stay_top") and q is not o]       # gloves and shoes worn over everything stay on top
    return arrange(body, stay + [q for q in order if q not in stay])


def cut_hidden(body):
    """For the download: takes away the skin (and the lower clothes) that lies well under other clothes, so it can never come
    through when the character moves. A spot only goes when there is cloth over it and all round it."""
    S, _ = _world(body)
    height = float(S[:, 2].max() - S[:, 2].min())
    cell, REACH, gone = 0.004 * height, 0.035 * height, {}
    rng = np.random.default_rng(3)
    plan = []
    worn = pieces()
    tris = _tris(body)
    skin_tree = BVHTree.FromPolygons(S.tolist(), tris.tolist())
    face_out = np.cross(S[tris[:, 1]] - S[tris[:, 0]], S[tris[:, 2]] - S[tris[:, 0]])         # (big faces count more)
    # the way out of the body in general: at the hem of its own underwear or in a crease a single face looks sideways
    wide, start = 0.008 * height, S.min(0) - 0.05 * height
    blocks = tuple(np.ceil((S.max(0) + 0.05 * height - start) / wide).astype(int) + 1)
    here = np.ravel_multi_index(tuple(((S[tris[:, 0]] - start) / wide).astype(np.int64).T), blocks)
    general = []
    for c in range(3):
        f = np.bincount(here, weights=face_out[:, c], minlength=int(np.prod(blocks))).reshape(blocks)
        for axis in (0, 1, 2, 0, 1, 2):
            f = f + np.roll(f, 1, axis) + np.roll(f, -1, axis)
        general.append(f.ravel()[here])
    skin_out = np.stack(general, 1)
    skin_out /= np.maximum(np.linalg.norm(skin_out, axis=1, keepdims=True), 1e-20)
    point_out = np.zeros_like(S)
    point_out[tris.ravel()] = np.repeat(skin_out, 3, 0)
    for o in [body] + worn[::-1]:
        over = worn if o is body else worn[:worn.index(o)]
        if not over:
            continue
        V, M = _world(o)
        trees, low, high = [], [], []
        for q in over:
            Q, _ = _world(q)
            trees.append(_tree(Q, _tris(q)))
            low.append(Q.min(0)); high.append(Q.max(0))
        near = np.nonzero(((V > np.min(low, 0)) & (V < np.max(high, 0))).all(1))[0]
        if not len(near):
            continue
        n = point_out[near] if o is body else np.zeros((len(near), 3))
        P = V[near]
        base = P.min(0) - 4 * cell
        size = tuple(np.ceil((P.max(0) + 4 * cell - base) / cell).astype(int) + 1)
        key = np.ravel_multi_index(tuple(((P - base) / cell).astype(np.int64).T), size)
        pick = rng.permutation(len(P))[:180000]
        if o is not body:                                               # (cloth has an inside too: always look away from the skin)
            for j in pick.tolist():
                n[j] = skin_out[skin_tree.find_nearest(Vector(P[j].tolist()))[2]]
        side = np.cross(n[pick], np.where(np.abs(n[pick][:, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        other = np.cross(n[pick], side)
        bare = np.zeros(len(pick), bool)
        for a, b in ((0, 0), (1, 0), (-0.5, 0.87), (-0.5, -0.87)):      # straight out, and leaning three ways
            go = np.nonzero(~bare)[0]
            way = n[pick[go]] + 1.1 * (a * side[go] + b * other[go])
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
            for j, p, w in zip(go.tolist(), P[pick[go]].tolist(), way.tolist()):
                p, w = Vector(p), Vector(w)
                if not any(t.ray_cast(p + w * (1e-5 * height), w, REACH)[0] is not None for t in trees):
                    bare[j] = True
        # a cell shows when a good part of the spots in and round it does (single odd points are no reason to keep skin)
        shows = np.bincount(key[pick[bare]], minlength=int(np.prod(size))).astype(np.float64).reshape(size)
        seen = np.bincount(key[pick], minlength=int(np.prod(size))).astype(np.float64).reshape(size)
        for axis in range(3):
            shows = shows + np.roll(shows, 1, axis) + np.roll(shows, -1, axis)
            seen = seen + np.roll(seen, 1, axis) + np.roll(seen, -1, axis)
        grid = shows > 0.2 * seen
        for axis in range(3):                                           # one cell of room round everything that shows
            grid = grid | np.roll(grid, 1, axis) | np.roll(grid, -1, axis)
        plan.append((o, near[~grid.ravel()[key] & (seen.ravel()[key] > 0)]))
    for o, hide in plan:                                                # (only now: every piece was looked at whole)
        if not len(hide):
            continue
        import bmesh
        away = np.zeros(len(o.data.vertices), bool)
        away[hide] = True
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.delete(bm, geom=[v for v, a in zip(bm.verts, away.tolist()) if a], context="VERTS")
        bm.to_mesh(o.data)
        bm.free()
        gone[o.name] = round(float(away.mean()), 3)
    print("INFO taken away under the clothes: %s" % gone, flush=True)
    return gone


def save(out_glb, out_blend):
    L.step("Saving the model")
    arm = bpy.data.objects["Skeleton"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o is arm or o.name == "Character" or o.name.startswith("Clothes"):
            o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                              export_animations=False)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)


if __name__ == "__main__":
    name, glb, blend = sys.argv[sys.argv.index("--") + 1:][:3]
    piece, worn = bpy.data.objects.get(name), pieces()
    if piece is None or piece not in worn:
        L.fail("This piece is not on the character any more.")
    L.step("Putting it over the other clothes")
    count, far = arrange(bpy.data.objects["Character"], [piece] + [q for q in worn if q is not piece])
    save(glb, blend)
    print("RESULT " + json.dumps({"pieces": len(worn), "list": listed(), "moved": count, "most": far}), flush=True)
