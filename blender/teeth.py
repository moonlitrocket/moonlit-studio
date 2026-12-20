# Moonlit Studio: the shape of the teeth and the tongue. Plain Python on purpose: the studio itself runs it while a slider
# moves (no Blender needed), and Blender runs the very same lines for the downloads.
#   make(data, look)   data: what faces.teeth_data() measured on this character, look: what the user chose (see clean())
#                      gives the points, the faces, the movements and where every tooth lies in them
#   ramps(look, lips)  the colours, one row for every kind of thing in the mouth
# A tooth has a name: U or L (upper, lower), L or R (the character's left or right), 1 to 8 counted from the middle.
import base64
import math
import random
from array import array

# every slider: (least, most, as Google's head has it)
ALL = {"length": (.4, 2.2, 1), "width": (.5, 1.15, 1), "edge": (-1, 1, 0), "front": (.6, 1.8, 1), "fangs": (0, 1, 0), "tusks": (0, 1, 0),
       "crooked": (0, 1, 0), "many": (4, 16, 16)}
ONE = {"length": (.3, 2.5, 1), "width": (.4, 1.5, 1), "edge": (-1, 1, 0), "lean": (-1, 1, 0), "turn": (-1, 1, 0), "out": (-1, 1, 0)}
TONGUE = {"length": (.5, 2.5, 1), "width": (.5, 1.2, 1), "thick": (.5, 1.4, 1), "point": (0, 1, 0), "fork": (0, 1, 0), "curl": (-1, 1, 0)}
COLOURS = {"teeth": "#ede6d6", "other": "#d9a520", "gums": "#bd6666", "tongue": "#cc6b6b"}
STYLES = {
    "Human": {},
    "Child": {"all": {"length": .72, "width": .88, "edge": -.15, "front": 1.15}, "colours": {"teeth": "#f6f2e8"}},
    "Bunny": {"all": {"front": 1.6, "length": .9, "edge": -.3}},
    "Cartoon": {"all": {"many": 8, "edge": -.9, "length": 1.1}, "colours": {"teeth": "#fbf9f2"}},
    "Vampire": {"all": {"fangs": .75}, "colours": {"teeth": "#f4f1e8"}},
    "Monster": {"all": {"edge": 1, "length": 1.5, "crooked": .35, "width": .95}, "colours": {"teeth": "#e0d3a8", "gums": "#8d3f46"}},
    "Orc": {"all": {"tusks": .9, "crooked": .3, "edge": .25, "many": 12}, "colours": {"teeth": "#ddcf9f", "gums": "#8a4a4a"}},
    "Old": {"all": {"crooked": .7, "width": .9, "length": .95}, "gone": ["UR2", "LL3", "UL5", "LR1"], "colours": {"teeth": "#c9b27a"}},
    "None": {"upper": False, "lower": False},
}
ROWS = {"U": 1, "L": 2}


def names():
    return [j + s + str(i) for j in "UL" for s in "RL" for i in range(1, 9)]


def clean(look):
    """Only what is known, only inside the limits"""
    def some(given, known):
        out = {}
        for k, (lo, hi, usual) in known.items():
            if k in (given or {}):
                v = float(given[k])
                v = min(max(v if v == v else usual, lo), hi)
                if abs(v - usual) > 1e-6:
                    out[k] = round(v, 4)
        return out
    look = look or {}
    all_, known = some(look.get("all"), ALL), set(names())
    if "many" in all_:
        all_["many"] = int(round(all_["many"] / 2) * 2)
    out = {"all": all_, "tongue": some(look.get("tongue"), TONGUE), "one": {}, "gone": sorted(known & set(look.get("gone") or [])),
           "painted": sorted(known & set(look.get("painted") or [])), "upper": look.get("upper") is not False, "lower": look.get("lower") is not False,
           "colours": {}, "seed": int(look.get("seed") or 0) % 100000}
    for k, v in (look.get("one") or {}).items():
        v = some(v, ONE) if k in known else {}
        if v:
            out["one"][k] = v
    for k, v in (look.get("colours") or {}).items():
        v = str(v).lower()
        if k in COLOURS and len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdef" for c in v[1:]):
            out["colours"][k] = v
    return out


def natural(seed):
    """Human teeth that are a little different for every character"""
    r = random.Random(seed)
    shade = r.random()
    light, dark = (246, 241, 230), (226, 212, 184)
    return clean({"all": {"length": r.uniform(.86, 1.16), "width": r.uniform(.93, 1.03), "edge": r.uniform(-.3, .12), "front": r.uniform(.92, 1.2),
                          "fangs": max(0, r.uniform(-.12, .14)), "crooked": r.uniform(0, .38) ** 1.2},
                  "colours": {"teeth": "#%02x%02x%02x" % tuple(round(a + (b - a) * shade) for a, b in zip(light, dark))}, "seed": r.randrange(1, 100000)})


def _soft(t):
    t = 0. if t < 0 else 1. if t > 1 else t
    return t * t * (3 - 2 * t)


def ramps(look, lips):
    """The colours of the skin behind the lips, the gums, the teeth, the tongue and the teeth in another colour: from the front of the mouth to the back"""
    given = (look or {}).get("colours") or {}
    own = lambda k: [int((given.get(k) or COLOURS[k])[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    dim = lambda c, stops: [(at, [a * m for a, m in zip(c, much)]) for at, much in stops]
    tooth = [(0, (1, 1, 1)), (.35, (.946, .933, .905)), (.7, (.538, .5, .452)), (1, (.237, .2, .179))]
    return [[(0, list(lips)), (.10, [a * b for a, b in zip(lips, (.92, .72, .72))]), (.35, [.38, .12, .12]), (1, [.06, .015, .015])],
            dim(own("gums"), [(0, (1, 1, 1)), (.4, (.838, .75, .75)), (1, (.216, .125, .125))]),
            dim(own("teeth"), tooth),
            dim(own("tongue"), [(0, (1, 1, 1)), (.35, (.9, .81, .833)), (1, (.2, .095, .095))]),
            dim(own("other"), tooth)]


def _along(arch, s):
    """The place and the outward direction at this length along the row"""
    n = len(arch["x"]) - 1
    f = (s - arch["from"]) / arch["step"]
    i = 0 if f < 0 else n - 1 if f >= n else int(f)
    t = f - i                                   # (past the ends it goes on straight)
    a, b = arch["nx"][i] + (arch["nx"][i + 1] - arch["nx"][i]) * min(max(t, 0), 1), arch["ny"][i] + (arch["ny"][i + 1] - arch["ny"][i]) * min(max(t, 0), 1)
    k = 1 / math.hypot(a, b)
    return arch["x"][i] + (arch["x"][i + 1] - arch["x"][i]) * t, arch["y"][i] + (arch["y"][i + 1] - arch["y"][i]) * t, a * k, b * k


def _skin(grid, x, z):
    """How deep the skin lies in front of this place, or None where there is none (between open lips)"""
    nx, nz, cells = grid["nx"], grid["nz"], grid["y"]
    u, v = (x - grid["x"]) / grid["cell"], (z - grid["z"]) / grid["cell"]
    i, j = int(u), int(v)
    if u < 0 or v < 0 or i >= nx - 1 or j >= nz - 1:
        return None
    four = cells[i * nz + j], cells[i * nz + j + 1], cells[(i + 1) * nz + j], cells[(i + 1) * nz + j + 1]
    u, v = u - i, v - j
    if None in four or max(four) - min(four) > 300:          # (an edge: the nearest one)
        one = four[(2 if u > .5 else 0) + (1 if v > .5 else 0)]
        return None if one is None else one * grid["unit"]
    return ((four[0] * (1 - v) + four[1] * v) * (1 - u) + (four[2] * (1 - v) + four[3] * v) * u) * grid["unit"]


def _tooth(tooth, arch, at, size, width, edge, lean, turn, out, wide):
    """One tooth in its new shape. at: how far it moved along the row"""
    A, O, Z, X, Y, half = tooth["a"], tooth["o"], tooth["z"], tooth["rx"], tooth["ry"], tooth["half"]
    root, tall, most, centre = tooth["root"], tooth["tall"], max(half), tooth["s"] + at
    mid, bins, gum = tooth["mid"], len(half) - 1, .28
    cl, sl, ct, st = math.cos(lean), math.sin(lean), math.cos(turn), math.sin(turn)
    point, flat = max(edge, 0), max(-edge, 0)
    P, proud = [], .015 * wide * min(1, max(max(width - 1, 0) * 2.5, flat))        # (a wider tooth stands a little in front)
    for a, o, z, rx, ry in zip(A, O, Z, X, Y):
        h = (z - root) / tall                       # 0 at the root, 1 at the tip
        a, o = a * width, o - mid
        if flat:                                    # a straight block: as wide everywhere as at its widest place, with an even edge
            f = min(max(h, 0), 1) * bins
            i = min(int(f), bins - 1)
            here = half[i] + (half[i + 1] - half[i]) * (f - i)
            a *= 1 + flat * min(most / max(here, .25 * most) - 1, 1.2) * _soft((h - .1) / .3)
            if h > .6:
                h += flat * (1 - h) * _soft((h - .6) / .3) * .85
        if point:
            k = 1 - point * .93 * max(h - .12, 0) ** 1.15 / .863
            a, o = a * k, o * (k if k > .06 else .06)
            h *= 1 + .18 * point * max(h, 0)
        h = gum + (h - gum) * size if h > gum else h
        up = (h - gum) * tall                       # (tall is negative for the upper row)
        if lean:
            a, up = a * cl + up * sl, up * cl - a * sl
        if turn:
            a, o = a * ct - o * st, o * ct + a * st
        x, y, nx, ny = _along(arch, centre + a)
        o += mid + out * wide + proud
        P.append((x + nx * o + rx, y + ny * o + ry, root + gum * tall + up))
    return P


def _behind(check, P, grid, move, much, gap):
    """How far this tooth has to go back to stay behind the skin"""
    worst = 0.
    for i in check:
        x, y, z = P[i]
        if move:
            mx, my, mz = move(x, y, z)
            x, y, z = x + much * mx, y + much * my, z + much * mz
        skin = _skin(grid, x, z)
        if skin is not None and skin + gap - y > worst:
            worst = skin + gap - y
    return worst


def make(data, look):
    look = clean(look)
    wide, gap, all_, r = data["wide"], .05 * data["wide"], look["all"], random.Random(1000 + look["seed"])
    get = lambda k: all_.get(k, ALL[k][2])
    few = get("many") // 2
    P, Q, K, parts, moves, gums = [], [], [], [], {k: [] for k in data["moves"]}, []
    skins = data["skins"]
    for row in "UL":
        arch, jaw = data["arch"][row], data["jaw"][row]
        go = lambda x, y, z, J=jaw: tuple(x * J[0][k] + y * J[1][k] + z * J[2][k] + J[3][k] for k in range(3))
        crook = {row + s + str(i): [r.uniform(-1, 1) for _ in range(4)] for s in "RL" for i in range(1, 9)}
        if not look["upper" if row == "U" else "lower"]:
            continue
        done, spans = [], []
        for side in "RL":
            mine = [data["teeth"][row + side + str(i)] for i in range(1, 9)]
            # every tooth has its place in the row: bigger ones push the others along, fewer ones become bigger
            front = get("front") if row == "U" else 1
            slot, usual = [], [t["wide"] for t in mine]
            for i in range(few):
                w = usual[i] * (front ** .6 if i == 0 else 1)
                slot.append(w * (look["one"].get(row + side + str(i + 1)) or {}).get("width", 1))
            grow = (sum(usual) / sum(usual[:few])) ** .7
            fit = grow if few < 8 else sum(usual) / sum(slot)
            place = was = 0.
            for i in range(few):
                name, t, c = row + side + str(i + 1), mine[i], crook[row + side + str(i + 1)]
                w = slot[i] * fit
                at = (place + w / 2) - (was + usual[i] / 2)
                place, was = place + w, was + usual[i]
                if name in look["gone"]:
                    continue
                one, crooked = look["one"].get(name) or {}, get("crooked")
                size = get("length") * (front if i == 0 else 1) * one.get("length", 1) * (1 + .22 * crooked * c[0]) * (grow ** .3)
                edge, broad = get("edge"), w / usual[i] * get("width")
                fang = get("fangs" if row == "U" else "tusks") if i == min(2, few - 1) else 0
                if fang:
                    size, edge = size * (1 + (1.1 if row == "U" else 1.5) * fang), max(edge, min(1, 1.6 * fang))
                    broad *= 1 + .22 * fang
                edge = min(max(edge + one.get("edge", 0), -1), 1)
                sign = 1 if side == "L" else -1
                how = (broad, edge, math.radians(15 * crooked * c[1] + 35 * one.get("lean", 0) * sign * (1 if row == "U" else -1)),
                               math.radians(24 * crooked * c[2] + 50 * one.get("turn", 0) * sign), .035 * crooked * c[3] + .15 * one.get("out", 0), wide)
                shape = _tooth(t, arch, sign * at, size, *how)
                for _ in range(12 if size > 1 else 0):      # never so long that it comes out under the chin of the closed mouth
                    tip = (min if row == "U" else max)(shape, key=lambda p: p[2])
                    ahead = _skin(skins["rest"], tip[0], tip[2] - (.12 if row == "U" else -.12) * wide)
                    if ahead is not None and ahead + gap - tip[1] < .3 * wide:
                        break
                    size = max(1, size * .88)
                    shape = _tooth(t, arch, sign * at, size, *how)
                done.append([name, t, shape])
                spans.append((t["s"] + sign * at, max(usual[i] * broad / 2, 1e-9), t["root"], t["tall"], min(1, 10 * (abs(at) / usual[i] + abs(broad - 1) + max(-edge, 0) / 5))))
        # the gum between two teeth goes back where a tooth stands now
        for i, x, y, z, s in data["gum"][row]:
            new = z
            for c, half, root, tall, changed in spans:
                u = abs(s - c) / half
                if u < 1.05:
                    h, most = (z - root) / tall, .26 + .2 * min(u, 1) ** 4
                    if h > most:
                        there = z + (root + tall * most - z) * changed
                        new = there if abs(there - z) > abs(new - z) else new
            if new != z:
                gums.append((i, x, y, z, new))
        # no tooth may come out through the face: what stands in front of the skin goes back, at rest and in every movement
        done.sort(key=lambda d: (1 if d[0][1] == "L" else -1) * int(d[0][2]))
        ease = lambda v: [max(v[max(i - 1, 0)] * .6, v[i], v[min(i + 1, len(v) - 1)] * .6) for i in range(len(v))]
        back = ease([_behind(t["check"], S, skins["rest"], None, 0, gap) for _, t, S in done])
        for d, b in zip(done, back):
            if b:
                d[2] = [(x, y + b, z) for x, y, z in d[2]]
        still = [_behind(t["check"], S, skins["still"], None, 0, gap) for _, t, S in done]
        push = {}
        for k, two in skins["moved"].items():
            worst = []
            for (_, t, S), s in zip(done, still):
                w = 0.
                for much, grid in zip((1, 2), two):
                    there = _behind(t["check"], S, grid, go if k == "Jaw" else None, much, gap)
                    w = max(w, (there - s) / much)
                worst.append(w)
            push[k] = ease(worst)
        for i, (name, t, S) in enumerate(done):
            start = len(P)
            P += S
            K += [4 if name in look["painted"] else 2] * len(S)
            Q += [[start + j for j in q] for q in t["quads"]]
            parts.append([name, start, len(S)])
            for k, v in moves.items():
                b = push[k][i] if k in push else 0
                v += [(lambda m: (m[0], m[1] + b, m[2]))(go(*p)) for p in S] if k == "Jaw" else [(0, b, 0)] * len(S)
    _tongue(data["tongue"], look["tongue"], wide, P, Q, K, parts, moves)
    front, deepest, line = data["front"], 2.2 * wide, data["corners"]
    middle, half = (line[0] + line[1]) / 2, (line[1] - line[0]) / 2
    deep = [min(max(min(max((y - front) / deepest, 0), 1) + .45 * _soft((abs(x - middle) / half - .45) / .6), 0), 1) for x, y, z in P]
    return {"points": P, "quads": Q, "kind": K, "deep": deep, "moves": moves, "parts": parts, "gums": gums}


def _tongue(t, look, wide, P, Q, K, parts, moves):
    get = lambda k: look.get(k, TONGUE[k][2])
    long_, width, thick, point, fork, curl = (get(k) for k in ("length", "width", "thick", "point", "fork", "curl"))
    start, rest, out, steps = len(P), [], [], len(t["axis"]) - 1

    def axis(v):                                # the middle of the tongue at this length: x and z at rest, then x, y and z when it is out
        f = min(max(v, 0), 1) * steps
        i = min(int(f), steps - 1)
        return [a + (b - a) * (f - i) for a, b in zip(t["axis"][i], t["axis"][i + 1])]
    deep = t["deep"]
    for (x, y, z), (mx, my, mz), along, across, low in zip(t["points"], t["out"], t["along"], t["across"], t["low"]):
        cx, cz, ox, oy, oz = axis(along)
        dx, dy, dz = x - cx, 0., z - cz             # from the middle of the tongue, at rest and out
        ex, ey, ez = x + mx - ox, y + my - oy, z + mz - oz
        v = along
        if fork:                                # two tips: the tongue ends earlier in its middle and at its sides
            u = abs(across)
            end = 1 - .36 * fork * max(1 - u / .5, 0) ** .8 - .12 * fork * max((u - .5) / .5, 0) ** 2
            if v > .5:
                v = .5 + (v - .5) * (end - .5) / .5
            cx, cz, ox, oy, oz = axis(v)
        slim = max((v - .25) / .75, 0)
        w = (1 + (width - 1) * _soft(v / .35)) * (1 - point * (1 - max(1 - slim, .02) ** .5))
        h = (1 + (thick - 1) * _soft(v / .35)) * (1 - max(point, .6 * fork) * (1 - max(1 - slim, .01) ** .45)) * (1 - .45 * fork * _soft((v - .55) / .45))
        apart = fork * _soft((v - .55) / .45) * min(abs(across) * 3, 1) * (1 if across > 0 else -1)
        rest.append((cx + dx * w + apart * .04 * wide, y + (along - v) * deep, cz - low + (dz + low) * h))
        ry = t["back"] - v * deep                   # (where the middle is at rest)
        X, Y, Z = cx + (ox - cx) * long_, ry + (oy - ry) * long_, cz + (oz - cz) * long_
        free = _soft((v - .45) / .55)
        out.append((X + ex * w + apart * .08 * wide, Y + ey, Z - low + (ez + low) * h + curl * free ** 1.5 * .42 * wide * (.5 + .5 * long_)))
    P += rest
    K += [3] * len(rest)
    Q += [[start + j for j in q] for q in t["quads"]]
    parts.append(["tongue", start, len(rest)])
    for k, v in moves.items():
        if k == "Tongue":
            v += [(a[0] - b[0], a[1] - b[1], a[2] - b[2]) for a, b in zip(out, rest)]
        else:
            v += t["moves"].get(k) or [(0, 0, 0)] * len(rest)


def packed(data, look):
    """The same for the page: plain numbers in base64, the faces as triangles"""
    new = make(data, look)
    def pack(kind, numbers):
        return base64.b64encode(array(kind, numbers).tobytes()).decode()
    flat = lambda rows: [v for row in rows for v in row]
    return {"points": pack("f", flat(new["points"])), "faces": pack("I", [i for a, b, c, d in new["quads"] for i in (a, b, c, a, c, d)]),
            "kind": new["kind"], "deep": pack("f", new["deep"]), "moves": {k: pack("f", flat(v)) for k, v in new["moves"].items()},
            "parts": new["parts"], "gums": [g[1:] for g in new["gums"]], "colours": ramps(look, data["lips"])}
