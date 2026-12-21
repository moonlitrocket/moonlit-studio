# Moonlit Studio, pose step: makes the model the page can bend, from the body and the joints (skeleton.json) alone.
# Nothing comes from another character or skeleton:
#   - the skeleton is built from skeleton.json, so joints the user moved by hand are where they put them
#   - the weights (which bone moves which point of the skin) are worked out on this body: a closed, lighter copy of
#     its surface is made, Blender spreads each bone's pull through that copy like heat from the bone, and every point
#     of the real body takes the weights of the nearest place on the copy. The body itself is never made lighter.
#   - every bone of the finished skeleton points straight up with no roll, so all joints share the world's own
#     directions: a joint's turn is then easy to mirror to the other side, and easy to give back to Blender (pose.json)
#
# blender -b --factory-startup --python pose_build.py -- <body model.glb> <skeleton.json> <out.glb>
# also written next to out.glb: .blend (the same character for the clothes step) and .npz (every point's four bones)
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

model_path, skeleton_path, out_path = sys.argv[sys.argv.index("--") + 1:][:3]
with open(skeleton_path, encoding="utf-8") as f:
    data = json.load(f)
joints = data["bones"]
FIRST = {"root": "pelvis", "pelvis": "spine_01", "spine_03": "neck_01", "spine_05": "neck_01", "hand_l": "middle_metacarpal_l", "hand_r": "middle_metacarpal_r"}

L.step("Reading the character")
bpy.ops.wm.read_factory_settings(use_empty=True)
model = L.one_mesh([o for o in L.import_file(model_path) if o.type == "MESH"], "Character")
V = L.coords(model)
count = len(V)
height = float(V[:, 2].max() - V[:, 2].min())


def advanced(joints):
    """The advanced skeleton, named like Unreal's own: the same joints the user placed, and more bones worked out from them:
    a root on the floor, five spine bones along the line of the three placed, a second neck bone, and two twist bones in
    every upper arm, forearm, thigh and calf. A limb bone keeps the first third of its limb, the twist bones the rest
    (twist_01 is the one at the far end), so the skin can turn bit by bit along the limb."""
    at = {j["name"]: np.array(j["head"], float) for j in joints}
    out = [{"name": "root", "parent": None, "head": [float(at["pelvis"][0]), float(at["pelvis"][1]), float(V[:, 2].min())]}] if "pelvis" in at else []
    spine = [at[k] for k in ("spine_01", "spine_02", "spine_03", "neck_01") if k in at]
    if len(spine) == 4:
        step = np.linalg.norm(np.diff(spine, axis=0), axis=1)
        reach = np.concatenate([[0], np.cumsum(step)])
        places = [np.array([np.interp(t * reach[-1], reach, [p[a] for p in spine]) for a in range(3)]) for t in np.arange(5) / 5]
    for j in joints:
        j = dict(j)
        name = j["name"]
        if name == "pelvis" and out:
            j["parent"] = "root"
        if len(spine) == 4 and name in ("spine_01", "spine_02", "spine_03"):
            j["head"] = places[int(name[-1]) - 1].tolist()
        if len(spine) == 4 and (name == "neck_01" or name.startswith("clavicle_")):
            j["parent"] = "spine_05"
        if name == "head" and "neck_01" in at:
            j["parent"] = "neck_02"
        out.append(j)
        if name == "spine_03" and len(spine) == 4:
            out += [{"name": "spine_04", "parent": "spine_03", "head": places[3].tolist()},
                    {"name": "spine_05", "parent": "spine_04", "head": places[4].tolist()}]
        if name == "neck_01" and "head" in at:
            out.append({"name": "neck_02", "parent": "neck_01", "head": ((at["neck_01"] + at["head"]) / 2).tolist()})
        for limb, end in (("upperarm", "lowerarm"), ("lowerarm", "hand"), ("thigh", "calf"), ("calf", "foot")):
            side = name[-2:]
            if name == limb + side and end + side in at:
                a, b = at[name], at[end + side]
                third = lambda k: (a + (b - a) * k / 3).tolist()
                j["tail"] = third(1)
                out += [{"name": "%s_twist_02%s" % (limb, side), "parent": name, "head": third(1), "tail": third(2)},
                        {"name": "%s_twist_01%s" % (limb, side), "parent": name, "head": third(2), "tail": b.tolist()}]
    return out


if data.get("advanced"):
    joints = advanced(joints)
names = [j["name"] for j in joints]
head = {j["name"]: np.array(j["head"], float) for j in joints}


def bone_end(j):
    """Where a bone points: its own tip when the joint finder measured one, else the next joint down the limb"""
    if "tail" in j and np.linalg.norm(np.array(j["tail"]) - head[j["name"]]) > 1e-4:
        return np.array(j["tail"], float)
    kids = [k["name"] for k in joints if k["parent"] == j["name"] and "twist" not in k["name"]]
    if kids:
        return head[FIRST[j["name"]]] if FIRST.get(j["name"]) in kids else head[kids[0]]
    up = head[j["name"]] - head[j["parent"]] if j["parent"] in head else np.array([0, 0, 1.0])
    return head[j["name"]] + up / max(np.linalg.norm(up), 1e-9) * 0.03 * height


def make_skeleton(name, straight):
    data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    made = {}
    for j in joints:
        bone = data.edit_bones.new(j["name"])
        bone.head = Vector(head[j["name"]])
        if straight:
            bone.tail = bone.head + Vector((0, 0, 0.02 * height))
            bone.roll = 0.0
        else:
            end = bone_end(j)
            if np.linalg.norm(end - head[j["name"]]) < 0.004 * height:
                end = head[j["name"]] + np.array([0, 0, 0.004 * height])
            bone.tail = Vector(end)
            bone.use_deform = j["name"] != "root"          # (the root moves the whole character, never a part of the skin)
        if j["parent"] in made:
            bone.parent = made[j["parent"]]
            bone.use_connect = False
        made[j["name"]] = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


L.step("Making a closed copy of the surface")
bpy.ops.object.select_all(action="DESELECT")
proxy = model.copy()
proxy.data = model.data.copy()
proxy.name = "Proxy"
bpy.context.scene.collection.objects.link(proxy)
proxy.data.materials.clear()
bpy.context.view_layer.objects.active = proxy
proxy.select_set(True)
proxy.data.remesh_voxel_size = height / 330.0
proxy.data.remesh_voxel_adaptivity = 0.0
bpy.ops.object.voxel_remesh()
if len(proxy.data.vertices) < 500:
    L.fail("The body's surface could not be closed for the weights.")

L.step("Working out which bone moves which part of the skin")
guide = make_skeleton("Guide", straight=False)
bpy.ops.object.select_all(action="DESELECT")
proxy.select_set(True)
guide.select_set(True)
bpy.context.view_layer.objects.active = guide
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
column = {n: i for i, n in enumerate(names)}
group_bone = {g.index: column[g.name] for g in proxy.vertex_groups if g.name in column}
P = L.coords(proxy)
PW = np.zeros((len(P), len(names)), np.float32)
for v in proxy.data.vertices:
    for g in v.groups:
        if g.group in group_bone:
            PW[v.index, group_bone[g.group]] = g.weight
empty = PW.sum(1) < 1e-6
if empty.mean() > 0.5:
    L.fail("The weights could not be worked out. Check in the Skeleton tab that every joint lies inside the body.")
proxy.data.calc_loop_triangles()
ptris = np.empty(len(proxy.data.loop_triangles) * 3, np.int64)
proxy.data.loop_triangles.foreach_get("vertices", ptris)
ptris = ptris.reshape(-1, 3)
if empty.any():
    # places the heat did not reach take their neighbours' weights
    pe = np.empty(len(proxy.data.edges) * 2, np.int64)
    proxy.data.edges.foreach_get("vertices", pe)
    pe = pe.reshape(-1, 2)
    a, b = np.concatenate([pe[:, 0], pe[:, 1]]), np.concatenate([pe[:, 1], pe[:, 0]])
    for _ in range(200):
        todo = PW.sum(1) < 1e-6
        if not todo.any():
            break
        got = np.zeros_like(PW)
        wanted = todo[a]                        # (only the places that still need it)
        np.add.at(got, a[wanted], PW[b[wanted]])
        PW[todo] = got[todo]
PW /= np.maximum(PW.sum(1, keepdims=True), 1e-12)


def skull_follows_head():
    """The face and the skull are one hard piece: the heat also gives them to the neck, and then the jaw and the eyelids
    stay behind when the head turns. All above the line from the chin to the base of the skull gets the head alone."""
    if "head" not in column or "neck_01" not in column:
        return
    H, N = head["head"], head["neck_01"]
    own = tuple(column[k] for k in ("head", "neck_02", "neck_01") if k in column)
    near = PW[:, own].sum(1) > .5
    Q = P[near]
    tall = Q[:, 2].max() - H[2]
    middle = Q[np.abs(Q[:, 0] - H[0]) < .12 * tall]
    levels = np.linspace(N[2], H[2] + .5 * tall, 60)
    front = np.array([middle[np.abs(middle[:, 2] - z) < .03 * tall][:, 1].min(initial=H[1]) for z in levels])      # (the face looks to -Y)
    face_front, low = front[levels > H[2]].min(), levels < H[2] + .25 * tall
    neck_front = front[low].max()
    out = np.nonzero(low & (front < neck_front + .6 * (face_front - neck_front)))[0]
    chin = np.array([front[out[0]], levels[out[0]]]) if len(out) and neck_front - face_front > .1 * tall else np.array([face_front, H[2]])
    chin[1] = min(chin[1], H[2])
    t = np.clip((P[:, 1] - H[1]) / min(chin[0] - H[1], -1e-6), 0, 1)           # 0 at the base of the skull, 1 at the chin
    above = (P[:, 2] - (H[2] + t * (chin[1] - H[2]))) / (.34 * tall)
    k = np.clip(above + 1, 0, 1)
    k = (k * k * (3 - 2 * k) * near)[:, None]
    only = np.zeros_like(PW)
    only[:, own[0]] = 1
    PW[:] = PW * (1 - k) + only * k
    print("HEAD chin at %.3f, base of the skull at %.3f" % (chin[1], H[2]), flush=True)


skull_follows_head()

L.step("Giving the weights to the real body")
tree = BVHTree.FromPolygons(P.tolist(), ptris.tolist())
loc, face = np.empty((count, 3)), np.empty(count, np.int64)
for i, p in enumerate(V.tolist()):
    hit = tree.find_nearest(p)
    loc[i] = hit[0]
    face[i] = hit[2]
tri = ptris[face]
A, B, C = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
v0, v1, v2 = B - A, C - A, loc - A
d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
bv = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
bw = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
bary = np.stack([np.clip(1 - bv - bw, 0, 1), bv, bw], 1)
bary /= bary.sum(1, keepdims=True)
weights = np.zeros((count, len(names)), np.float32)
for k in range(3):
    weights += bary[:, k, None].astype(np.float32) * PW[tri[:, k]]
for o in (proxy, guide):
    bpy.data.objects.remove(o, do_unlink=True)

# the four strongest bones of every point, adding up to 1 (what a game and the page use)
order = np.argsort(-weights, axis=1)[:, :4]
top = np.take_along_axis(weights, order, 1)
lost = top.sum(1) < 1e-6
top[lost] = 0
top[lost, 0] = 1.0
order[lost, 0] = column.get("pelvis", 0)
top /= top.sum(1, keepdims=True)

L.step("Binding the character to the bones")
model.vertex_groups.clear()
groups = [model.vertex_groups.new(name=n) for n in names]
for b in range(len(names)):
    for slot in range(4):
        mine = np.nonzero((order[:, slot] == b) & (top[:, slot] > 1e-4))[0]
        rounded = np.round(top[mine, slot], 3)
        for w in np.unique(rounded):                    # points with the same weight are written together
            if w > 0:
                groups[b].add(mine[rounded == w].tolist(), float(w), "ADD")
arm = make_skeleton("Skeleton", straight=True)
model.parent = arm
model.modifiers.new("Skeleton", "ARMATURE").object = arm

L.step("Saving the model")
bpy.ops.object.select_all(action="DESELECT")
model.select_set(True)
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
                          export_animations=False)
stem = os.path.splitext(out_path)[0]
np.savez(stem + ".npz", names=np.array(names), order=order.astype(np.int32), top=top.astype(np.float32))
bpy.ops.wm.save_as_mainfile(filepath=stem + ".blend")
print("RESULT " + json.dumps({"bones": len(names), "loose_points": int(lost.sum()), "unreached": float(empty.mean())}), flush=True)
