# Moonlit Studio: one skin colour for the whole character, after its parts are joined.
#
# A joined character keeps one material (and one picture) per part: the body's, the head's, each hand's. This finds
# the skin of every one of them, and can move them all to ONE colour.
#
# Where the skin is: colour alone cannot tell (a cartoon face's orange cheeks are as close to its golden hair as to
# its own throat). So the skin is GROWN over the surface: it starts at the join lines (neck, wrists: surely skin; at
# the front only, because hair hangs over the nape) and spreads from point to point while the colour changes gently
# and stays in the band of hue all skin has. A hairline, an eyebrow, the edge of a top are sharp changes: it stops.
# A model with no join lines starts from its most common skin-like colour instead.
#
# Brown or red hair is as skin-like as skin, so a face is never measured on its hair: the eyes are found first and the
# colour is read from the cheeks and the nose. Only what is close to that colour is skin, point by point and then
# again pixel by pixel.
#
# Then each part's skin is shifted so its middle lands on the target. The light and dark inside the skin (muscle
# shading, red cheeks, knuckles) stay, because every skin pixel moves by the same step.
#
# blender -b --factory-startup --python colour.py -- <model.glb> <params.json> [<out.glb>]
#   params.json  {}                       only look: report the skin colour of every material
#                {"target": [r, g, b]}    (0..1, as on screen) move all skin to this colour and write <out.glb>
#                {"match": "<material>"}  make every part's skin the same as that part's: its colour, how much light and
#                                         shade it has, and its shine (roughness)
#                {"match": ..., "target": [r, g, b]}   the same, but in this colour
#   The report names each skin's part: Head (where the eyes are), Body (the biggest), Left hand, Right hand.
# Prints STEP lines while it works, then RESULT {json} or FAIL message.
import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blinklib
import studio_lib as L

args = sys.argv[sys.argv.index("--") + 1:]
src, params_path = args[0], args[1]
out = args[2] if len(args) > 2 else None
with open(params_path, encoding="utf-8") as f:
    P = json.load(f)
target = P.get("target")
match = P.get("match")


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


EDGE = float(os.environ.get("SKIN_EDGE", 4.0))              # two neighbouring points are the same skin when their colours differ less than this
bpy.ops.wm.read_factory_settings(use_empty=True)
L.step("Reading the model")
model = L.one_mesh(L.import_file(src), "Model")
me = model.data
if not me.uv_layers:
    L.fail("This model has no colour pictures, so there is no skin colour to change.")
me.calc_loop_triangles()
tri, tri_loops, tri_mat = L.triangle_facts(me)          # of every triangle: its points, its corners, its material
n_tri, V = len(tri), L.coords(model)
uv = L.whole(me, me.uv_layers[0].name, np.float32, 2)
height = float(V[:, 2].max() - V[:, 2].min())

L.step("Reading the colours")
pictures, nodes = {}, {}                    # material number -> its picture's pixels / picture node
corner = np.zeros((n_tri, 3, 3), np.float32)        # the colour (Lab) under every triangle corner
known = np.zeros(n_tri, bool)
for index, mat in enumerate(me.materials):
    node = L.base_node(mat)
    mine = tri_mat == index
    if node is None or node.image.size[0] == 0 or not mine.any():
        continue
    same = next((i for i in nodes if nodes[i].image == node.image), None)
    px = pictures[same] if same is not None else L.pixels(node.image)
    pictures[index], nodes[index] = px, node
    h, w = px.shape[:2]
    at = uv[tri_loops[mine]]
    x = np.clip((at[..., 0] % 1.0 * w).astype(int), 0, w - 1)
    y = np.clip((at[..., 1] % 1.0 * h).astype(int), 0, h - 1)
    corner[mine] = to_lab(px[y, x, :3])
    known |= mine
if not known.any():
    L.fail("This model has no colour pictures, so there is no skin colour to change.")
# every point's colour: the middle of its corners
flat = tri[known].ravel()
seen = np.bincount(flat, minlength=len(V))
colour = np.stack([np.bincount(flat, corner[known].reshape(-1, 3)[:, a], len(V)) for a in range(3)], 1) / np.maximum(seen, 1)[:, None]
hue = np.degrees(np.arctan2(colour[:, 2], colour[:, 1]))
chroma = np.hypot(colour[:, 1], colour[:, 2])
skinlike = (seen > 0) & (hue > 15) & (hue < 75) & (chroma > 6) & (colour[:, 0] > 10) & (colour[:, 0] < 97)

L.step("Finding the skin")
# where to start: the points beside a join line (a line where two materials meet), in front of the line's middle
first = np.full(len(V), -1, np.int32)
border = np.zeros(len(V), bool)
for c in range(3):
    v = tri[:, c]
    fresh_v = first[v] < 0
    first[v[fresh_v]] = tri_mat[fresh_v]
    border[v] |= first[v] != tri_mat
seeds = np.zeros(len(V), bool)
if border.any():
    points = V[border]
    lo, hi = points.min(0) - 0.04 * height, points.max(0) + 0.04 * height
    maybe = np.nonzero(skinlike & (V > lo).all(1) & (V < hi).all(1))[0]
    for start in range(0, len(maybe), 20000):
        some = maybe[start:start + 20000]
        apart = np.zeros((len(some), len(points)), np.float32)
        for a in range(3):
            apart += np.subtract.outer(V[some, a], points[:, a]).astype(np.float32) ** 2
        close = apart.min(1) < (0.035 * height) ** 2
        ring = apart <= (0.12 * height) ** 2
        seeds[some] = close & (V[some, 1] < (ring @ points[:, 1].astype(np.float32)) / np.maximum(ring.sum(1), 1))
# the face: its colour is read from the cheeks and the nose, just under the eyes
def far(lab, mid):
    """How far colours are from a skin colour: up to 1 it is that skin, in light or in shade"""
    d = lab - mid
    return np.sqrt((d[..., 0] / np.where(d[..., 0] < 0, 26.0, 36.0)) ** 2 + (d[..., 1] / 15.0) ** 2 + (d[..., 2] / 18.0) ** 2)


brow = np.inf                               # above this height a loose patch of skin colour is hair
face_index = None                           # the material the face is on
refs = {}                                   # material number -> its skin colour, measured where it is surely skin
neck = None
info = os.path.join(os.path.dirname(os.path.abspath(src)), "info.json")
if os.path.isfile(info):
    with open(info, encoding="utf-8") as f:
        neck = json.load(f).get("neck")
eyes, found = blinklib.find_eyes(model, neck)
if found:
    L_in, R_in = np.array(eyes["L"]["inner"]), np.array(eyes["R"]["inner"])
    wide = max(np.linalg.norm(np.array(e["inner"]) - np.array(e["outer"])) for e in eyes.values())
    mid_eye = (L_in + R_in) / 2
    brow = mid_eye[2] + 0.8 * wide
    half = 0.5 * np.linalg.norm(L_in - R_in) + 0.5 * wide
    top, low = mid_eye[2] - 0.35 * wide, mid_eye[2] - 1.2 * wide
    tri_mid = V[tri].mean(1)
    on = (known & (np.abs(tri_mid[:, 0] - mid_eye[0]) < half) & (tri_mid[:, 2] < top) & (tri_mid[:, 2] > low)
          & (np.abs(tri_mid[:, 1] - mid_eye[1]) < 1.0 * wide))
    if on.sum() >= 6:
        index = int(np.bincount(tri_mat[on]).argmax())
        on &= tri_mat == index
        # the picture itself is read inside these triangles (a light head has only a few points there)
        share = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)], np.float32) / 6
        at = np.einsum("sk,tkc->tsc", share, uv[tri_loops[on]]).reshape(-1, 2)
        px = pictures[index]
        h, w = px.shape[:2]
        lab = to_lab(px[np.clip((at[:, 1] % 1.0 * h).astype(int), 0, h - 1), np.clip((at[:, 0] % 1.0 * w).astype(int), 0, w - 1), :3])
        mid = np.median(lab, 0)
        for _ in range(3):
            near = lab[far(lab, mid) < 0.7]
            mid = np.median(near, 0) if len(near) > 20 else mid
        refs[index] = mid.astype(np.float32)
        face_index = index
        face = np.zeros(len(V), bool)
        face[tri[on].ravel()] = True
        seeds |= face & (far(colour, mid) < 0.8)
        print("FACE skin Lab {} in material {}, from {} triangles".format(mid.round(1), index, int(on.sum())), flush=True)
for index in pictures:                      # the other parts: beside their join line
    mine = seeds & (first == index)
    if index not in refs and mine.sum() >= 20:
        refs[index] = np.median(colour[mine], 0).astype(np.float32)
for index, mid in refs.items():
    mine = first == index
    skinlike[mine] &= far(colour[mine], mid) < 1.15
seeds &= skinlike
if not refs:
    # no join lines: the most common skin-like colour
    some = colour[skinlike]
    if len(some) < 200:
        L.fail("No skin was found on this model.")
    mid = np.median(some, 0)
    for reach in (30.0, 20.0, 14.0):
        near = some[np.linalg.norm((some - mid) * np.array([0.6, 1, 1], np.float32), axis=1) < reach]
        mid = np.median(near, 0) if len(near) > 100 else mid
    seeds = skinlike & (np.linalg.norm((colour - mid) * np.array([0.6, 1, 1], np.float32), axis=1) < 6)
edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
step = (colour[edges[:, 0]] - colour[edges[:, 1]]) * np.array([0.5, 1, 1], np.float32)
edges = edges[skinlike[edges[:, 0]] & skinlike[edges[:, 1]] & (np.linalg.norm(step, axis=1) < EDGE)]
# the patches of gently changing skin-like colour: every point takes the lowest number it can reach
label = np.arange(len(V))
both = np.concatenate([edges, edges[:, ::-1]])
both = both[np.argsort(both[:, 0], kind="stable")]
ends, starts = np.unique(both[:, 0], return_index=True)     # every point that has neighbours, and where its list starts
for _ in range(2000):
    new = label.copy()
    if len(both):
        new[ends] = np.minimum(label[ends], np.minimum.reduceat(label[both[:, 1]], starts))
    for _ in range(4):
        new = new[new]
    if (new == label).all():
        break
    label = new

# a patch is skin when enough of the starting points lie in it
count = np.bincount(label[seeds], minlength=len(V))
skin = (count[label] >= min(20, max(3, seeds.sum() // 20))) & skinlike
print("SKIN points {} of {}, from {} starting points".format(int(skin.sum()), len(V), int(seeds.sum())), flush=True)

tri_area = np.empty(n_tri, np.float32)
me.loop_triangles.foreach_get("area", tri_area)
# skin that no join line reaches (legs under shorts, a midriff): a patch joins when most of it has the colour of
# the skin already found on its own part
size = np.bincount(label, minlength=len(V))
vert_mat = first
for index in sorted(pictures):
    mine = skin & (vert_mat == index)
    if mine.sum() < 50:
        continue
    mid = np.median(colour[mine], 0)
    alike = skinlike & (vert_mat == index) & (np.linalg.norm((colour - mid) * np.array([0.5, 1, 1], np.float32), axis=1) < 6)
    share = np.bincount(label[alike], minlength=len(V)) / np.maximum(size, 1)
    skin |= skinlike & (vert_mat == index) & (share[label] > 0.5) & (size[label] >= 200)
    if index in refs:                       # an ear behind the hair, also on a light model with few points
        near = skinlike & (vert_mat == index) & (far(colour, refs[index]) < 0.75) & (V[:, 2] < brow)
        share = np.bincount(label[near], minlength=len(V)) / np.maximum(size, 1)
        skin |= skinlike & (vert_mat == index) & (share[label] > 0.6) & (size[label] >= max(6, 0.001 * (vert_mat == index).sum()))
print("SKIN points with the patches no join line reaches {}".format(int(skin.sum())), flush=True)
def rough_source(index):
    """Where a material's roughness comes from: (picture node, colour channel) or (socket, None), or None"""
    mat = me.materials[index]
    b = next((x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED"), None) if mat and mat.use_nodes else None
    if b is None:
        return None
    sock = b.inputs["Roughness"]
    if not sock.links:
        return sock, None
    node, out = sock.links[0].from_node, sock.links[0].from_socket
    if node.type == "TEX_IMAGE" and node.image:
        return node, 0
    if node.type in ("SEPARATE_COLOR", "SEPARATE_RGB") and node.inputs[0].links:
        pic = node.inputs[0].links[0].from_node
        if pic.type == "TEX_IMAGE" and pic.image and pic.image.size[0]:
            return pic, list(node.outputs).index(out)
    return None


rough_pixels = {}


def skin_roughness(index, mine):
    """The middle roughness of a material's skin, or None when it cannot be read"""
    src = rough_source(index)
    if src is None:
        return None
    node, channel = src
    if channel is None:
        return float(node.default_value)
    if node.image.name not in rough_pixels:
        rough_pixels[node.image.name] = L.pixels(node.image)
    px = rough_pixels[node.image.name]
    h, w = px.shape[:2]
    at = uv[tri_loops[mine]].reshape(-1, 2)[::max(1, int(mine.sum()) * 3 // 200000)]
    return float(np.median(px[np.clip((at[:, 1] % 1.0 * h).astype(int), 0, h - 1), np.clip((at[:, 0] % 1.0 * w).astype(int), 0, w - 1), channel]))


shine_done = {}


def same_shine(s, step):
    """Moves a skin's roughness by step, only where its skin is; 1 when something changed"""
    node, channel = rough_source(s["index"])
    if channel is None:
        node.default_value = float(np.clip(node.default_value + step, 0, 1))
        return 1
    if node.image.name in shine_done:           # a picture shared by two parts is changed once
        node.image = shine_done[node.image.name]
        return 0
    px = rough_pixels[node.image.name].copy()
    h, w = px.shape[:2]
    mine = (tri_mat == s["index"]) & (weight[tri].max(1) > 0)
    cover = np.zeros((h, w, 4), np.float32)
    L.paint_change(cover, uv[tri_loops[mine]], np.repeat(weight[tri[mine]][..., None], 3, 2))
    px[..., channel] = np.clip(px[..., channel] + step * cover[..., 0], 0, 1)
    fresh = bpy.data.images.new(node.image.name + "_Shine", w, h, alpha=True)
    fresh.colorspace_settings.name = node.image.colorspace_settings.name
    fresh.pixels.foreach_set(px.ravel())
    fresh.pack()
    shine_done[node.image.name] = fresh
    node.image = fresh
    return 1


tri_skin = skin[tri].all(1) & known
skins = []
for index in sorted(pictures):
    mine = tri_skin & (tri_mat == index)
    if mine.sum() < 50:
        continue
    spots = corner[mine].reshape(-1, 3)
    if index in refs:                       # the middle of all its skin (cheeks alone are redder than a throat), never its hair
        close = spots[far(spots, refs[index]) < 0.8]
        spots = close if len(close) > 100 else spots
    mid = np.median(spots, 0).astype(np.float32)
    rgb = from_lab(mid[None])[0]
    # how much light and shade, and how much colour change, the skin has (the middle two thirds of its colours)
    some = spots[far(spots, mid) < 1.0]           # every part measured the same way: only the colours of its skin
    some = some if len(some) > 100 else spots
    lo, hi = np.percentile(some[::max(1, len(some) // 400000)], [16, 84], axis=0)
    spread = np.maximum((hi - lo) / 2, 0.3).astype(np.float32)
    skins.append({"material": me.materials[index].name, "index": index, "mid": mid, "spread": spread,
                  "centre": V[np.unique(tri[mine])].mean(0), "rough": skin_roughness(index, mine),
                  "rgb": [round(float(v), 4) for v in rgb], "lab": [round(float(v), 1) for v in mid],
                  "share": round(float(tri_area[mine].sum() / tri_area.sum()), 4)})
    print("SKIN {} Lab {} spread {} roughness {} share of the whole surface {:.3f}".format(skins[-1]["material"], mid.round(1), spread.round(1),
          None if skins[-1]["rough"] is None else round(skins[-1]["rough"], 3), skins[-1]["share"]), flush=True)
if not skins:
    L.fail("No skin was found on this model.")
# which part each skin is: the one with the face is the head, the biggest other one the body, the rest are hands
rest = sorted((s for s in skins if s["index"] != face_index), key=lambda s: -s["share"])
for s in skins:
    s["part"] = "Head" if s["index"] == face_index else "Body" if rest and s is rest[0] else None
for s in rest[1:]:
    s["part"] = ("Left hand" if s["centre"][0] > 0 else "Right hand") if s["centre"][2] < rest[0]["centre"][2] + 0.1 * height else None
for k, s in enumerate(skins):
    s["part"] = s["part"] or "Part %d" % (k + 1)
    if sum(t["part"] == s["part"] for t in skins) > 1:
        s["part"] += " %d" % sum(t["part"].startswith(s["part"]) for t in skins[:k + 1])
report = [{k: s[k] for k in ("material", "part", "rgb", "lab", "share")} for s in skins]
if target is None and match is None:
    print("RESULT " + json.dumps({"skins": report}), flush=True)
    sys.exit(0)

L.step("Changing the skin colour" if match is None else "Making all skin the same")
ref = None
if match is not None:
    ref = next((s for s in skins if s["material"] == match or s["part"] == match), None)
    if ref is None:
        L.fail("That part's skin was not found any more. Look at the skin again and pick a part.")
to_mid = to_lab(np.array([target], np.float32))[0] if target is not None else ref["mid"]
# how much of the change each point gets: all of it inside the skin, fading out over a few points at its edge
weight = skin.astype(np.float32)
all_edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
links = np.maximum(np.bincount(all_edges.ravel(), minlength=len(V)), 1)
for _ in range(2):
    around = (np.bincount(all_edges[:, 0], weight[all_edges[:, 1]], len(V)) + np.bincount(all_edges[:, 1], weight[all_edges[:, 0]], len(V))) / links
    # a little outwards, up to the hairline and the eyelids: the hair itself is kept out pixel by pixel below
    weight = np.maximum(weight, np.minimum(2 * around, 1)).astype(np.float32)


def matched(lab, s):
    """The skin's colours made like the reference skin's: its middle lands on the goal, and its light and shade and its
    colour change are made as strong as the reference's. In a new colour, the shading grows or shrinks with the light."""
    ratio = np.clip(ref["spread"] / s["spread"], 0.6, 1.7)
    shade = float(np.clip(to_mid[0] / max(float(ref["mid"][0]), 1.0), 0.5, 1.5))
    light = np.clip(to_mid[0] + (lab[..., 0] - s["mid"][0]) * ratio[0] * shade, 0, 100)
    return np.concatenate([light[..., None], to_mid[1:] + (lab[..., 1:] - s["mid"][1:]) * ratio[1:]], -1)


def moved(lab, mid):
    """The skin's colours, moved so that mid lands on the target. The lightness bends instead of sliding: black stays
    black and white stays white, so a light skin keeps its shading and never turns into a white sheet."""
    bend = np.log(np.clip(to_mid[0], 4, 96) / 100) / np.log(np.clip(mid[0], 4, 96) / 100)
    bend = min(bend, 1.5)                   # a light skin made dark: its freckles and shading must not grow stronger
    light = np.clip(to_mid[0] * (np.clip(lab[..., 0], 0, 100) / max(float(s["mid"][0]), 1.0)) ** bend, 0, 100)
    keep = np.clip(light / max(float(to_mid[0]), 1.0), 0, 1)[..., None]          # deep shade has less colour
    return np.concatenate([light[..., None], (lab[..., 1:] - mid[1:]) * 0.9 + to_mid[1:] * (0.35 + 0.65 * keep)], -1)


changed, done = 0, {}
for s in skins:
    index = s["index"]
    node = nodes[index]
    if node.image.name in done:             # two materials on one picture: it is changed once
        node.image = done[node.image.name]
        continue
    if ref is None and float(np.linalg.norm(to_mid - s["mid"])) < 0.8:
        continue                            # already this colour
    if ref is not None and s is ref and target is None:
        continue                            # the skin all the others copy
    px = pictures[index]
    h, w = px.shape[:2]
    # the weights drawn into the picture's own layout
    mine = (tri_mat == index) & (weight[tri].max(1) > 0)
    cover = np.zeros((h, w, 4), np.float32)
    L.paint_change(cover, uv[tri_loops[mine]], np.repeat(weight[tri[mine]][..., None], 3, 2))
    for start in range(0, h, 512):          # in strips, to keep memory low on big pictures
        mask = cover[start:start + 512, :, :1]
        if not mask.any():
            continue
        part = px[start:start + 512]
        lab = to_lab(part[..., :3])
        mask = mask * np.clip((1.5 - far(lab, s["mid"])) / 0.5, 0, 1)[..., None]      # not the hair, brows or lips inside it
        part[..., :3] = part[..., :3] * (1 - mask) + from_lab(moved(lab, s["mid"]) if ref is None else matched(lab, s)) * mask
    fresh = bpy.data.images.new(me.materials[index].name + "_Skin", w, h, alpha=True)
    fresh.pixels.foreach_set(px.ravel())
    fresh.pack()
    done[node.image.name] = fresh
    node.image = fresh
    changed += 1

if ref is not None and ref["rough"] is not None:
    L.step("Making the shine the same")
    shined = 0
    for s in skins:
        if s is ref or s["rough"] is None or abs(s["rough"] - ref["rough"]) < 0.02:
            continue
        shined += same_shine(s, ref["rough"] - s["rough"])
    print("SHINE {} skins changed to roughness {:.2f}".format(shined, ref["rough"]), flush=True)

L.step("Saving the model")
L.export_glb(model, out)
print("RESULT " + json.dumps({"skins": report, "changed": changed, "match": ref["part"] if ref is not None else None,
                              "target": [round(float(v), 4) for v in (target if target is not None else from_lab(to_mid[None])[0])]}), flush=True)
