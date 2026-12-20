# Moonlit Studio: makes a lighter copy of a model for the screen only. The full model is never touched.
# blender -b --factory-startup --python lighter.py -- <model.glb> <out.glb> <triangles> <widest picture> <widest other pictures>
#
# Points that lie close together become one point: wide apart where the surface is flat, close together where it turns
# quickly (eyes, ears, fingers, folds) and along the borders of the picture on the surface. Every file the studio shows was
# written by Blender, so the file is read and written directly, which takes seconds for millions of triangles.
import json
import os
import struct
import sys
import tempfile
import threading
import time

import numpy as np

TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
LEVELS = 6                                # box sizes, each twice as wide as the one before
FINEST = 0.3                              # the smallest box, next to the width all boxes would have if they were the same
STARTED = time.time()


def step(text):
    print("STEP " + text, flush=True)


def note(text):
    print("{:6.1f}s {}".format(time.time() - STARTED, text), flush=True)


class Glb:
    def __init__(self, path):
        self.bytes = np.fromfile(path, np.uint8)          # (read whole, so the studio may replace the file meanwhile)
        size = struct.unpack("<I", self.bytes[12:16].tobytes())[0]
        self.json = json.loads(self.bytes[20:20 + size].tobytes())
        self.data = self.bytes[28 + size:]

    def view(self, number):
        v = self.json["bufferViews"][number]
        at = v.get("byteOffset", 0)
        return self.data[at:at + v["byteLength"]]

    def read(self, number):
        a = self.json["accessors"][number]
        kind, wide = TYPES[a["componentType"]], WIDE[a["type"]]
        if "bufferView" not in a:
            found = np.zeros((a["count"], wide), kind)
        else:
            v = self.json["bufferViews"][a["bufferView"]]
            if v.get("byteStride", 0) not in (0, wide * kind().itemsize):
                raise ValueError("an interleaved file")
            at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
            found = np.frombuffer(self.data[at:at + a["count"] * wide * kind().itemsize], kind).reshape(-1, wide)
        if "sparse" in a:                   # (Blender writes blink shapes this way: only the points that move)
            s, found = a["sparse"], found.copy()
            iv, vv = s["indices"], s["values"]
            idx = np.frombuffer(self.view(iv["bufferView"])[iv.get("byteOffset", 0):], TYPES[iv["componentType"]], s["count"])
            found[idx] = np.frombuffer(self.view(vv["bufferView"])[vv.get("byteOffset", 0):], kind, s["count"] * wide).reshape(-1, wide)
        return found


def numbered(keys):
    """(how many different keys there are, the number of each row's key)"""
    order = np.argsort(keys)               # (the order of equal keys does not matter)
    ordered = keys[order]
    new = np.empty(len(keys), bool)
    new[:1] = True
    np.not_equal(ordered[1:], ordered[:-1], out=new[1:])
    number = np.empty(len(keys), np.int32)
    number[order] = np.cumsum(new) - 1
    return int(new.sum()), number


def reach(number, count, rows):
    """The highest and the lowest of each column, for each number from 0 to count (every number is used)"""
    order = np.argsort(number)
    start = np.searchsorted(number[order], np.arange(count))
    sides = [rows[order, i] for i in range(rows.shape[1])]
    return [(np.maximum.reduceat(x, start), np.minimum.reduceat(x, start)) for x in sides]


def mean(number, count, rows, weight=None):
    many = np.bincount(number, weight, count)
    return np.stack([np.bincount(number, rows[:, i] if weight is None else rows[:, i] * weight, count) for i in range(rows.shape[1])], 1) / np.maximum(many, 1e-12)[:, None]


def lighter(parts, wanted):
    """parts: the primitives of one mesh. Gives back the same primitives with far fewer points."""
    P = np.concatenate([p["POSITION"] for p in parts])
    N = np.concatenate([p["NORMAL"] for p in parts])
    UV = np.concatenate([p["TEXCOORD_0"] for p in parts]) if all("TEXCOORD_0" in p for p in parts) else np.zeros((len(P), 2), np.float32)
    first = np.cumsum([0] + [len(p["POSITION"]) for p in parts])
    which = np.repeat(np.arange(len(parts), dtype=np.uint64), np.diff(first))
    tris = np.concatenate([p["index"].reshape(-1, 3).astype(np.int64) + first[i] for i, p in enumerate(parts)])
    owner = np.repeat(np.arange(len(parts)), [len(p["index"]) // 3 for p in parts])

    # the points of the surface itself: where the picture has a border a point stands in the file twice or more
    bits = np.ascontiguousarray(P).view(np.uint32).astype(np.uint64)
    mixed = bits[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ bits[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ bits[:, 2] * np.uint64(0x165667B19E3779F9)
    # (the two lips lie on the same spot, but they go different ways when the mouth opens: they stay two)
    goes = np.zeros(len(P), np.float32)
    for k in range(len(parts[0]["targets"])):
        goes += np.concatenate([p["targets"][k]["POSITION"][:, 1] for p in parts])
    if goes.any():
        mixed ^= (goes + 0.0).view(np.uint32).astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)
    count, own = numbered(mixed ^ (mixed >> np.uint64(29)))
    place, way = mean(own, count, P), mean(own, count, N)
    border = np.bincount(own, minlength=count) > 1
    note("surface points {} of {}".format(count, len(P)))

    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    big = np.argmax(np.abs(way), axis=1)
    side = (big * 2 + (way[np.arange(count), big] < 0)).astype(np.int64)      # the two sides of a thin thing stay apart
    a, b, c = (P[tris[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    del a, b, c
    low = place.min(axis=0)

    # boxes in boxes: each level is twice as wide as the one below. A box knows how much is lost when all its points
    # become one, and the loss that is allowed is then chosen so that about the wanted number of points is left.
    fine = (area / (wanted * 0.5)) ** 0.5 * FINEST
    at = np.floor((place - low) / fine).astype(np.int64)
    boxes, lost, above, now = [], [], [], None
    room, bits_side = 20, 3
    if goes.any() and at.max() < 65536:
        step_ = np.abs(goes).max() / 12
        far = np.round(mean(own, count, goes[:, None])[:, 0] / step_).astype(np.int64)
        side, room, bits_side = side + 8 * (far - far.min()), 16, 12
    sums, many_in, edge = way, np.ones(count), border
    for level in range(LEVELS):
        if level:
            at = at >> 1
        many, up = numbered(((at[:, 0] << room | at[:, 1]) << room | at[:, 2]) << bits_side | side)
        one = np.empty(many, np.int64)
        one[up] = np.arange(len(up))
        at, side = at[one], side[one]
        sums = np.stack([np.bincount(up, sums[:, i], many) for i in range(3)], 1)
        many_in = np.bincount(up, many_in, many)
        edge = np.bincount(up, edge, many) > 0
        turn = np.maximum(1 - np.linalg.norm(sums, axis=1) / many_in, 0)            # 0: flat
        above.append(up)
        boxes.append(many)
        lost.append((turn + 0.002 + 0.02 * edge) * 4.0 ** level if level else np.zeros(many))
    note("boxes {}".format(boxes))

    def chosen(most):
        # from the widest box down: the first one that loses little enough; open[level]: the boxes nothing wider took
        free, taken = np.ones(boxes[-1], bool), []
        for level in range(LEVELS - 1, -1, -1):
            take = free & (lost[level] <= most)
            taken.append(take)
            if level:
                free = (free & ~take)[above[level]]
        return taken[::-1]

    lo, hi = -12.0, 12.0
    for _ in range(26):
        most = 2.0 ** ((lo + hi) / 2)
        left = sum(int(t.sum()) for t in chosen(most))
        lo, hi = ((lo + hi) / 2, hi) if left > wanted * 0.5 else (lo, (lo + hi) / 2)
    start, number = 0, None
    for level, take in reversed(list(enumerate(chosen(2.0 ** hi)))):
        name = np.where(take, start + np.cumsum(take) - 1, -1)
        start += int(take.sum())
        if number is not None:
            from_above = number[above[level + 1]]
            name = np.where(from_above >= 0, from_above, name)
        number = name
    groups, number = start, number[above[0]]
    note("{} points".format(groups))
    spot, turned = mean(number, groups, place), mean(number, groups, way)
    turned /= np.maximum(np.linalg.norm(turned, axis=1), 1e-9)[:, None]
    mine = number[own]

    # on the picture: a point keeps one place per material and per piece of the picture
    key = mine.astype(np.uint64) << np.uint64(4) | which
    many, vert = numbered(key)
    spread = np.zeros(many, bool)
    for hi, lo in reach(vert, many, UV):
        spread |= hi - lo > 1 / 64
    block = np.where(spread[vert], ((np.floor(UV[:, 0] * 128).astype(np.int64) & 1023) << 10) | (np.floor(UV[:, 1] * 128).astype(np.int64) & 1023), 0).astype(np.uint64)
    many, vert = numbered(vert.astype(np.uint64) << np.uint64(20) | block)
    note("points in the file {}".format(many))
    one = np.empty(many, np.int64)
    one[vert[::-1]] = np.arange(len(vert))[::-1]          # one original point of each new one (for the bones)
    uv, home = mean(vert, many, UV), mine[one]
    # where several places on the picture share one point, each place is moved by what the point moved, or the picture jumps
    pieces = np.bincount(home, minlength=groups) > 1
    moved = spot[home] - mean(vert, many, P)
    look = pieces[home]
    some = np.nonzero(look[vert[tris[:, 0]]] | look[vert[tris[:, 1]]] | look[vert[tris[:, 2]]])[0]
    t = tris[some]
    e1, e2 = (P[t[:, 1]] - P[t[:, 0]]).astype(np.float64), (P[t[:, 2]] - P[t[:, 0]]).astype(np.float64)
    up = np.cross(e1, e2)
    size = np.maximum((up * up).sum(axis=1), 1e-30)
    weight = np.repeat(np.sqrt(size), 3)
    corner = vert[t].reshape(-1)
    across, along = np.cross(e2, up), np.cross(up, e1)
    for i, (hi, lo) in enumerate(reach(vert, many, UV)):
        d1, d2 = UV[t[:, 1], i] - UV[t[:, 0], i], UV[t[:, 2], i] - UV[t[:, 0], i]
        slope = (d1[:, None] * across + d2[:, None] * along) / size[:, None]
        slope = mean(corner, many, np.repeat(slope, 3, axis=0), weight)
        # (never further than the points it stands for, or it would show a colour from another part of the picture)
        uv[:, i] = np.clip(uv[:, i] + (slope * moved).sum(axis=1) * look, lo, hi)
    note("places on the picture")

    flat = mine[tris]
    good = (flat[:, 0] != flat[:, 1]) & (flat[:, 1] != flat[:, 2]) & (flat[:, 2] != flat[:, 0])
    tris, owner, flat = vert[tris[good]], owner[good], flat[good]
    # the same triangle made by several small ones counts once
    turn = np.argmin(flat, axis=1)
    rows = np.arange(len(flat))
    f = [flat[rows, (turn + i) % 3].astype(np.uint64) for i in range(3)]
    key = (f[0] << np.uint64(42)) ^ (f[1] << np.uint64(21)) ^ f[2]
    _, keep = np.unique(key, return_index=True)
    tris, owner = tris[keep], owner[keep]
    # a triangle that was folded over would look dark: it is turned round
    a, b, c = (spot[home[tris[:, i]]] for i in range(3))
    back = (np.cross(b - a, c - a) * (turned[home[tris[:, 0]]] + turned[home[tris[:, 1]]] + turned[home[tris[:, 2]]])).sum(axis=1) < 0
    tris[back] = tris[back][:, ::-1]
    note("triangles {}, {} turned round".format(len(tris), int(back.sum())))

    out = []
    for i, p in enumerate(parts):
        mytris = tris[owner == i]
        used, index = np.unique(mytris, return_inverse=True)
        new = {"POSITION": spot[home[used]].astype(np.float32), "NORMAL": turned[home[used]].astype(np.float32), "index": index.reshape(-1).astype(np.uint32)}
        if "TEXCOORD_0" in p:
            new["TEXCOORD_0"] = uv[used].astype(np.float32)
        for name in ("JOINTS_0", "WEIGHTS_0"):
            if name in p:
                new[name] = p[name][one[used] - first[i]]
        if p["targets"]:
            # a blink shape: how far the surface point moves, as a mean over the points it stands for
            new["targets"] = []
            for k, shape in enumerate(p["targets"]):
                got = {}
                for name in shape:
                    moved = np.concatenate([q["targets"][k][name] for q in parts])
                    got[name] = mean(number, groups, mean(own, count, moved))[home[used]].astype(np.float32)
                new["targets"].append(got)
        else:
            new["targets"] = []
        out.append(new)
    return out


def pictures(glb, plan):
    """Makes the pictures smaller; plan: image number -> widest side. Gives back number -> (bytes, kind)."""
    import OpenImageIO as oiio
    out = {}

    def work(number, widest):
        image = glb.json["images"][number]
        raw = glb.view(image["bufferView"]).tobytes()
        with tempfile.TemporaryDirectory() as folder:
            src = os.path.join(folder, "a.jpg" if "jpeg" in image["mimeType"] else "a.png")
            with open(src, "wb") as f:
                f.write(raw)
            buf = oiio.ImageBuf(src)
            spec = buf.spec()
            if spec.nchannels == 4:                  # see-through parts need a PNG
                if np.asarray(buf.get_pixels(oiio.UINT8))[..., 3].min() < 250:
                    if max(spec.width, spec.height) <= widest:
                        return
                    kind = "png"
                else:
                    buf, kind = oiio.ImageBufAlgo.channels(buf, (0, 1, 2)), "jpg"
            else:
                kind = "jpg"
            size = min(1.0, widest / max(spec.width, spec.height))
            if size < 1:
                buf = oiio.ImageBufAlgo.resize(buf, "box", 0, oiio.ROI(0, round(spec.width * size), 0, round(spec.height * size), 0, 1, 0, buf.nchannels))
            dst = os.path.join(folder, "b." + kind)
            buf.specmod().attribute("Compression", "jpeg:90")
            buf.set_write_format(oiio.UINT8)
            if not buf.write(dst):
                return
            with open(dst, "rb") as f:
                made = f.read()
        if size < 1 or len(made) < len(raw):
            out[number] = (made, "image/png" if kind == "png" else "image/jpeg")

    jobs = [threading.Thread(target=work, args=job) for job in plan.items()]
    for i in range(0, len(jobs), 4):
        for j in jobs[i:i + 4]:
            j.start()
        for j in jobs[i:i + 4]:
            j.join()
    return out


def main():
    src, out, wanted, widest, widest_other = sys.argv[sys.argv.index("--") + 1:][:5]
    wanted, widest, widest_other = int(wanted), int(widest), int(widest_other)
    step("Making a lighter copy for the screen")
    glb = Glb(src)
    old = glb.json
    total = sum(old["accessors"][p["indices"]]["count"] // 3 for m in old["meshes"] for p in m["primitives"])

    colour = {t["index"] for m in old.get("materials", []) for t in [m.get("pbrMetallicRoughness", {}).get("baseColorTexture")] if t}
    colour = {old["textures"][t]["source"] for t in colour}
    plan = {i: widest if i in colour else widest_other for i in range(len(old.get("images", [])))}
    made = {}
    painter = threading.Thread(target=lambda: made.update(pictures(glb, plan)))
    painter.start()

    blobs, views, accessors, size = [], [], [], 0

    def put(blob):
        nonlocal size
        blob = bytes(blob)
        views.append({"buffer": 0, "byteOffset": size, "byteLength": len(blob)})
        blob += b"\0" * (-len(blob) % 4)
        blobs.append(blob)
        size += len(blob)
        return len(views) - 1

    def write(rows, kind, like=None):
        a = {"bufferView": put(np.ascontiguousarray(rows).tobytes()), "componentType": {v: k for k, v in TYPES.items()}[rows.dtype.type], "count": len(rows), "type": kind}
        if kind == "VEC3":
            a["min"], a["max"] = rows.min(axis=0).tolist(), rows.max(axis=0).tolist()
        if like is not None and old["accessors"][like].get("normalized"):
            a["normalized"] = True
        accessors.append(a)
        return len(accessors) - 1

    new = json.loads(json.dumps(old))
    kinds = {"POSITION": "VEC3", "NORMAL": "VEC3", "TEXCOORD_0": "VEC2", "JOINTS_0": "VEC4", "WEIGHTS_0": "VEC4"}
    after = 0
    for mesh in new["meshes"]:
        parts = []
        for p in mesh["primitives"]:
            part = {name: glb.read(n) for name, n in p["attributes"].items() if name in kinds}
            part["index"] = glb.read(p["indices"]).reshape(-1)
            part["targets"] = [{name: glb.read(n) for name, n in shape.items() if name == "POSITION"} for shape in p.get("targets", [])]
            parts.append(part)
        have = sum(len(p["index"]) // 3 for p in parts)
        share = max(wanted * have / total, min(have, 30000))
        light = lighter(parts, share) if have > 1.3 * share else parts
        for p, part in zip(mesh["primitives"], light):
            after += len(part["index"]) // 3
            p["attributes"] = {name: write(part[name], kinds[name], p["attributes"][name]) for name in kinds if name in part}
            p["indices"] = write(part["index"].reshape(-1), "SCALAR")
            if part["targets"]:
                p["targets"] = [{name: write(rows, "VEC3") for name, rows in shape.items()} for shape in part["targets"]]
    for skin in new.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = write(glb.read(skin["inverseBindMatrices"]), "MAT4")
    new.pop("animations", None)
    painter.join()
    note("pictures done")
    for i, image in enumerate(new.get("images", [])):
        blob, kind = made.get(i, (None, image["mimeType"]))
        image["bufferView"], image["mimeType"] = put(glb.view(old["images"][i]["bufferView"]) if blob is None else blob), kind
    new.update(bufferViews=views, accessors=accessors, buffers=[{"byteLength": size}])
    head = json.dumps(new, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 4)
    with open(out, "wb") as f:
        f.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(head) + size, len(head), 0x4E4F534A))
        f.write(head)
        f.write(struct.pack("<II", size, 0x004E4942))
        for blob in blobs:
            f.write(blob)
    note("done")
    print("RESULT " + json.dumps({"before": total, "after": after, "bytes": 28 + len(head) + size}), flush=True)


if __name__ == "__main__":
    main()
