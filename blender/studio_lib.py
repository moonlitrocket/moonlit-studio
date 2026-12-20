# Shared helpers for the Moonlit Studio Blender scripts (prepare.py, join.py).
import hashlib
import json
import math
import os
import struct
import sys
import uuid

import bpy
import numpy as np
from mathutils import Matrix


def step(text):
    """One line the web page shows while the job runs"""
    print("STEP " + text, flush=True)


def fail(text):
    """Stops the job with a message for the user"""
    print("FAIL " + text, flush=True)
    sys.stdout.flush()
    os._exit(2)


# ---------------------------------------------------------------- the same model in Blender's own format
# Opening and saving a GLB of millions of triangles takes Blender many seconds, its own format about one. So every model
# a step saves or opens is also kept as a .blend in the project's "fast" folder (STUDIO_FAST, set by studio.py), named
# after a mark inside the GLB. It is only a helper: without it the GLB is opened, with the same result.
FAST_KEEP = 4                    # how many models
FAST_ROOM = 2 << 30              # and how many bytes they may take together
waiting = {}                     # a model that was opened from its GLB: the name its fast file gets


def fast_name(path):
    folder = os.environ.get("STUDIO_FAST")
    if not folder:
        return None
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) < 20 or head[:4] != b"glTF":
            return None
        mark = json.loads(f.read(struct.unpack("<I", head[12:16])[0])).get("asset", {}).get("extras", {}).get("studio")
        if not isinstance(mark, str) or not mark.isalnum():
            f.seek(0)
            whole = hashlib.sha1()
            while chunk := f.read(1 << 24):
                whole.update(chunk)
            mark = whole.hexdigest()
    return os.path.join(folder, mark + ".blend")


def fast_open(path):
    """The objects of a fast file, or None"""
    try:
        with bpy.data.libraries.load(path) as (there, wanted):
            wanted.objects = there.objects
        found = [o for o in wanted.objects if o is not None]
        for o in found:
            bpy.context.scene.collection.objects.link(o)
        os.utime(path)
        return found or None
    except (OSError, RuntimeError):
        return None


def fast_save(obj, path):
    """Keeps one plain mesh object (as one_mesh makes it). A problem here never stops the job."""
    fresh = path[:-6] + "_new.blend"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        bpy.data.libraries.write(fresh, {obj}, compress=False)
        os.replace(fresh, path)
        room, folder = 0, os.path.dirname(path)
        files = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".blend")]
        for i, f in enumerate(sorted(files, key=os.path.getmtime, reverse=True)):
            room += os.path.getsize(f)
            if i and (i >= FAST_KEEP or room > FAST_ROOM):
                os.remove(f)
    except (OSError, RuntimeError) as problem:
        print("No fast file: {}".format(problem), flush=True)
        if os.path.isfile(fresh):
            os.remove(fresh)


def import_file(path):
    """Imports a GLB / glTF / FBX / OBJ file and returns the new objects"""
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    fast = fast_name(path) if ext == ".glb" else None
    if fast and os.path.isfile(fast):
        found = fast_open(fast)
        if found:
            return found
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)   # GLB splits the surface at picture borders
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        fail("This file type is not supported: " + ext + " (use GLB, FBX or OBJ)")
    new = [o for o in bpy.data.objects if o not in before]
    if fast:
        waiting[new[0].name if new else ""] = fast
    return new


def one_mesh(objects, name):
    """Turns everything imported into ONE plain mesh object in world space: no skeleton, no parents, no shape keys,
    one UV layer called UVMap. Everything else that came with the file is removed."""
    meshes = [o for o in objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        fail("No 3D model was found in the file.")
    fast = next((waiting.pop(o.name) for o in objects if o.name in waiting), None)
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        if o.data.shape_keys:
            o.shape_key_clear()
        world = o.matrix_world.copy()
        o.parent = None
        o.data.transform(world)
        if world.determinant() < 0:
            o.data.flip_normals()
        o.matrix_world = Matrix.Identity(4)
        o.vertex_groups.clear()
        uvs = o.data.uv_layers
        if len(uvs):
            keep = (uvs.active or uvs[0]).name
            for layer_name in [l.name for l in uvs if l.name != keep]:
                uvs.remove(uvs[layer_name])
            uvs[0].name = "UVMap"
        for attr in ("custom_normal", "sharp_edge", "sharp_face"):
            if attr in o.data.attributes:
                o.data.attributes.remove(o.data.attributes[attr])
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    model = meshes[0]
    for o in objects:
        try:
            if o != model and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        except ReferenceError:
            pass
    model.name = name
    model.data.name = name
    if fast and fast_ready(model):
        fast_save(model, fast)
    return model


def coords(obj):
    return whole(obj.data, "position", np.float32, 3).astype(np.float64)


def set_coords(obj, V):
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(V, dtype=np.float64).ravel())
    obj.data.update()


def base_node(mat):
    """The picture node that feeds the material's base colour (or None)"""
    if not mat or not mat.use_nodes:
        return None
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and any(l.to_socket.name == "Base Color" for l in n.outputs[0].links):
            return n
    return None


def pixels(img):
    w, h = img.size
    p = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(p)
    return p.reshape(h, w, 4)


def read_glb(path):
    """(the JSON part, the data part) of a GLB"""
    with open(path, "rb") as f:
        raw = f.read()
    size = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + size]), memoryview(raw)[28 + size:]


def plain(obj):
    """Whether the object is only a smooth surface with pictures, as one_mesh makes it: those are saved the quick way"""
    me = obj.data
    if me.shape_keys or obj.modifiers or len(obj.vertex_groups) or obj.parent or obj.matrix_world != Matrix.Identity(4):
        return False
    if len(me.uv_layers) > 1 or len(me.color_attributes) or len(me.materials) == 0 or any(m is None for m in me.materials):
        return False
    if any(a in me.attributes for a in ("custom_normal", "sharp_edge")):
        return False
    if "sharp_face" in me.attributes:
        if whole(me, "sharp_face", bool).any():
            return False
    return True


def whole(me, name, kind, wide=1):
    """One attribute of a mesh, all of it at once (hundreds of times quicker than point by point)"""
    layer = me.attributes.get(name)
    if layer is None:
        return np.zeros((0, wide) if wide > 1 else 0, kind)
    rows = np.empty(len(layer.data) * wide, kind)
    layer.data.foreach_get("vector" if wide > 1 else "value", rows)
    return rows.reshape(-1, wide) if wide > 1 else rows


def materials_of(me):
    found = whole(me, "material_index", np.int32)
    return found if len(found) else np.zeros(len(me.polygons), np.int32)


def fast_ready(obj):
    """Makes the mesh what Blender gives when it opens the GLB: triangles only, one point per place, no loose points.
    False when the object is not a plain surface."""
    me = obj.data
    if not plain(obj):
        return False
    for name in [a.name for a in me.attributes if not a.is_internal and not a.is_required and a.name not in ("UVMap", "material_index", "sharp_face")]:
        me.attributes.remove(me.attributes[name])
    V = whole(me, "position", np.float32, 3) + np.float32(0)
    bits = V.view(np.uint32).astype(np.uint64)
    mixed = bits[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ bits[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ bits[:, 2] * np.uint64(0x165667B19E3779F9)
    mixed ^= mixed >> np.uint64(29)
    ordered = np.sort(mixed)
    corner = whole(me, ".corner_vert", np.int32)
    used = np.zeros(len(V), bool)
    used[corner] = True
    if used.all() and len(me.loops) == 3 * len(me.polygons) and (ordered[1:] != ordered[:-1]).all():
        return True
    # built again from its triangles
    me.calc_loop_triangles()
    many = len(me.loop_triangles)
    loops, owner = np.empty(many * 3, np.int32), np.empty(many, np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("polygon_index", owner)
    material = materials_of(me)
    _, first, number = np.unique(mixed, return_index=True, return_inverse=True)
    if not np.array_equal(V[first][number], V):
        return False                            # (two places with one mark: practically never)
    tris = number[corner[loops]].reshape(-1, 3)
    good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris, loops, material = tris[good], loops.reshape(-1, 3)[good].ravel(), material[owner[good]]
    keep, tris = np.unique(tris, return_inverse=True)
    tris = tris.reshape(-1).astype(np.int32)
    new = bpy.data.meshes.new(me.name)
    new.vertices.add(len(keep))
    new.vertices.foreach_set("co", V[first][keep].ravel())
    new.loops.add(len(tris))
    new.loops.foreach_set("vertex_index", tris)
    new.polygons.add(len(tris) // 3)
    new.polygons.foreach_set("loop_start", np.arange(0, len(tris), 3, np.int32))
    for m in me.materials:
        new.materials.append(m)
    new.polygons.foreach_set("material_index", material)
    if len(me.uv_layers):
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].uv.foreach_get("vector", uv)
        new.uv_layers.new(name="UVMap", do_init=False).uv.foreach_set("vector", uv.reshape(-1, 2)[loops].ravel())
    new.update(calc_edges=True)
    new.validate()
    new.shade_smooth()
    obj.data = new
    bpy.data.meshes.remove(me)
    return True


def quick_glb(obj, path, mark):
    """Writes the GLB directly. Blender itself writes a tiny file with the same materials first, so materials and
    pictures are exactly its own. False when something is not as expected; nothing is written then."""
    me = obj.data
    material = materials_of(me)
    slots = [int(m) for m in np.nonzero(np.bincount(material, minlength=len(me.materials)))[0]]
    small = bpy.data.meshes.new("Small")
    small.from_pydata([p for i in slots for p in ((i, 0, 0), (i + .5, 0, 0), (i, 1, 0))], [], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(slots))])
    for i in slots:
        small.materials.append(me.materials[i])
    small.polygons.foreach_set("material_index", np.arange(len(slots), dtype=np.int32))
    has_uv = len(me.uv_layers) > 0
    if has_uv:
        small.uv_layers.new(name="UVMap")
    small.shade_smooth()
    stand_in = bpy.data.objects.new("Small", small)
    bpy.context.scene.collection.objects.link(stand_in)
    blender_glb(stand_in, path)
    head, data = read_glb(path)
    os.remove(path)
    bpy.data.objects.remove(stand_in)
    bpy.data.meshes.remove(small)
    names = {"POSITION", "NORMAL"} | ({"TEXCOORD_0"} if has_uv else set())
    if len(head["meshes"]) != 1 or len(head["nodes"]) != 1 or len(head["meshes"][0]["primitives"]) != len(slots):
        return False
    if any(set(p["attributes"]) != names for p in head["meshes"][0]["primitives"]):
        return False

    V, N = whole(me, "position", np.float32, 3), np.empty(len(me.vertices) * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    V, N = (a.reshape(-1, 3)[:, (0, 2, 1)] * np.float32((1, 1, -1)) + np.float32(0) for a in (V, N))      # Y up
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    corner = whole(me, ".corner_vert", np.int32)
    if has_uv:
        UV = whole(me, me.uv_layers[0].name, np.float32, 2)
        UV[:, 1] = 1 - UV[:, 1]
        UV = np.ascontiguousarray(UV + np.float32(0))
        place = UV.view(np.uint64).reshape(-1)
    blobs, views, accessors, size = [], [], [], 0

    def put(blob, target=None):
        nonlocal size
        views.append({"buffer": 0, "byteOffset": size, "byteLength": len(blob), **({"target": target} if target else {})})
        blobs.append(blob)
        blobs.append(b"\0" * (-len(blob) % 4))
        size += len(blob) + len(blobs[-1])
        return len(views) - 1

    def write(rows, kind, target):
        a = {"bufferView": put(memoryview(np.ascontiguousarray(rows)).cast("B"), target), "componentType": 5125 if kind == "SCALAR" else 5126, "count": len(rows), "type": kind}
        if kind == "VEC3":
            a["min"], a["max"] = rows.min(axis=0).tolist(), rows.max(axis=0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    for slot, part in zip(slots, head["meshes"][0]["primitives"]):
        mine = np.nonzero(np.repeat(material == slot, 3))[0] if len(slots) > 1 else slice(None)
        v = corner[mine]
        used = np.zeros(len(V), bool)
        used[v] = True
        points = np.nonzero(used)[0]
        number = np.cumsum(used, dtype=np.uint32) - np.uint32(1)
        index = number[v]
        if has_uv:
            # a point stands in the file once for each place it has on the picture: nearly all have one
            p = place[mine]
            lead = np.zeros(len(V), np.uint64)
            lead[v] = p
            where = np.empty(len(V), np.int64)
            where[v] = np.arange(len(v)) if isinstance(mine, slice) else mine
            more = np.nonzero(lead[v] != p)[0]
            spots = where[points]
            if len(more):
                order = more[np.lexsort((p[more], v[more]))]
                new = np.ones(len(order), bool)
                new[1:] = (v[order[1:]] != v[order[:-1]]) | (p[order[1:]] != p[order[:-1]])
                index[order] = (len(points) + np.cumsum(new) - 1).astype(np.uint32)
                points = np.concatenate([points, v[order[new]]])
                spots = np.concatenate([spots, order[new] if isinstance(mine, slice) else mine[order[new]]])
        part["attributes"] = {"POSITION": write(V[points], "VEC3", 34962), "NORMAL": write(N[points], "VEC3", 34962)}
        if has_uv:
            part["attributes"]["TEXCOORD_0"] = write(UV[spots], "VEC2", 34962)
        part["indices"] = write(index, "SCALAR", 34963)
    for image in head.get("images", []):
        old = head["bufferViews"][image["bufferView"]]
        at = old.get("byteOffset", 0)
        image["bufferView"] = put(data[at:at + old["byteLength"]])
    head["nodes"][0]["name"], head["meshes"][0]["name"] = obj.name, me.name
    asset = head.pop("asset")
    asset["extras"] = {"studio": mark}
    head = {"asset": asset, **head, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": size}]}
    head = json.dumps(head, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(head) + size, len(head), 0x4E4F534A))
        f.write(head)
        f.write(struct.pack("<II", size, 0x004E4942))
        for blob in blobs:
            f.write(blob)
    return True


def blender_glb(obj, path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True)


def export_glb(obj, path):
    """Saves a model as a GLB, and beside it in Blender's own format for the next step"""
    if plain(obj):
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.material_slot_remove_unused()
        for image in {n.image for m in obj.data.materials if m.use_nodes for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}:
            if image.is_dirty or image.packed_file is None:
                image.pack()
        mark = uuid.uuid4().hex
        if fast_ready(obj) and quick_glb(obj, path, mark):
            if os.environ.get("STUDIO_FAST"):
                fast_save(obj, os.path.join(os.environ["STUDIO_FAST"], mark + ".blend"))
            return
    blender_glb(obj, path)


def head_only(obj, floor):
    """Takes away everything below this height"""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    M = np.array(obj.matrix_world)
    z = (coords(obj) @ M[:3, :3].T + M[:3, 3])[:, 2]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.vertices.foreach_set("select", (z < floor).tolist())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")


def preview_glb(path, normals=True):
    """Writes everything, with its shapes, for the page to play: with small pictures, quick to load"""
    for image in bpy.data.images:
        if image.size[0] > 2048 or image.size[1] > 2048:
            k = 2048 / max(image.size)
            image.scale(max(1, int(image.size[0] * k)), max(1, int(image.size[1] * k)))
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True,
                              export_morph=True, export_morph_normal=normals, export_animations=False)


def triangle_facts(me):
    """Of every triangle: its three points, its three corners (loops) and its material number"""
    if len(me.loops) == 3 * len(me.polygons):           # a mesh of triangles only: read in one go
        return whole(me, ".corner_vert", np.int32).reshape(-1, 3), np.arange(len(me.loops), dtype=np.int32).reshape(-1, 3), materials_of(me)
    me.calc_loop_triangles()
    many = len(me.loop_triangles)
    tri, loops, mat = np.empty(many * 3, np.int32), np.empty(many * 3, np.int32), np.empty(many, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("material_index", mat)
    return tri.reshape(-1, 3), loops.reshape(-1, 3), mat


def triangles(obj):
    return triangle_facts(obj.data)[0]


def find_neck(V, F, grid=96):
    """Finds the neck of a head, bust or body from its surface alone (Z up; V points, F triangles). The model is cut
    at many levels, each cut is drawn on a small grid and filled in, and the main mass is followed from the top down,
    always taking the blob that lies under the one above (so a braid or ponytail hanging beside the neck is not
    followed). The neck is the narrowest level after the head's widest one. A body with no head: the top of its stub.
    Returns {"z", "x", "y", "r", "top", "found", "whole"} or None when nothing could be found. "whole": the lowest
    height at which a level cut still goes through the whole neck."""
    lo, hi = V.min(0), V.max(0)
    height = hi[2] - lo[2]
    wide = max(hi[0] - lo[0], hi[1] - lo[1])
    if height <= 0 or wide <= 0 or len(F) < 100:
        return None
    cell = wide / grid * 1.0001
    levels = int(np.clip(height / cell, 40, 500))
    thick = height / levels
    side = grid + 2
    T = V[F]                                    # triangles x 3 corners x 3
    tz_lo, tz_hi = T[:, :, 2].min(1), T[:, :, 2].max(1)

    def cut_at(z):
        """The surface cut at height z, drawn on the grid (true lines, so big triangles leave no gaps)"""
        occ = np.zeros((side, side), bool)
        tri = T[(tz_lo < z) & (tz_hi > z)]
        if len(tri) == 0:
            return occ
        d = tri[:, :, 2] - z
        d[d == 0] = 1e-12
        ends = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            crossing = d[:, i] * d[:, j] < 0
            with np.errstate(divide="ignore", invalid="ignore"):
                t = d[:, i] / (d[:, i] - d[:, j])
            ends.append((crossing, tri[:, i, :2] + t[:, None] * (tri[:, j, :2] - tri[:, i, :2])))
        crossing = np.stack([e[0] for e in ends], 1)            # triangles x 3 edges
        points = np.stack([e[1] for e in ends], 1)              # triangles x 3 edges x 2
        ok = crossing.sum(1) == 2
        seg = points[ok][crossing[ok]].reshape(-1, 2, 2)        # the two points where each triangle meets the level
        if len(seg) == 0:
            return occ
        longest = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).max()
        steps = int(min(max(np.ceil(longest / (cell * 0.5)), 1), 200)) + 1
        share = np.linspace(0, 1, steps)[None, :, None]
        dots = (seg[:, None, 0] * (1 - share) + seg[:, None, 1] * share).reshape(-1, 2)
        gx = np.clip(((dots[:, 0] - lo[0]) / cell).astype(int), 0, grid - 1) + 1
        gy = np.clip(((dots[:, 1] - lo[1]) / cell).astype(int), 0, grid - 1) + 1
        occ[gx, gy] = True
        return occ

    def grow(seed, allowed):
        """Flood fill: everything in 'allowed' that can be reached from 'seed'"""
        out = seed & allowed
        while True:
            new = out.copy()
            new[1:, :] |= out[:-1, :]
            new[:-1, :] |= out[1:, :]
            new[:, 1:] |= out[:, :-1]
            new[:, :-1] |= out[:, 1:]
            new &= allowed
            if (new == out).all():
                return out
            out = new

    border = np.zeros((side, side), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    column, prev, peak, valley = [], None, 0.0, None
    for k in range(levels):
        occ = cut_at(hi[2] - (k + 0.5) * thick)
        solid = ~grow(border, ~occ)             # the outline and everything it encloses
        if prev is None:
            if not solid.any():
                continue
            # the biggest blob of the top level
            best, left = None, solid.copy()
            while left.any():
                at = np.argwhere(left)[0]
                seed = np.zeros_like(left)
                seed[at[0], at[1]] = True
                blob = grow(seed, left)
                left &= ~blob
                if best is None or blob.sum() > best.sum():
                    best = blob
            blob = best
        else:
            touching = solid & prev
            if not touching.any():
                break
            # of the blobs under the one above, the one that shares most with it
            best, best_share, left = None, 0, touching.copy()
            while left.any():
                at = np.argwhere(left)[0]
                seed = np.zeros_like(left)
                seed[at[0], at[1]] = True
                blob = grow(seed, solid)
                share = int((blob & prev).sum())
                left &= ~blob
                if share > best_share:
                    best, best_share = blob, share
            blob = best
        cells = np.argwhere(blob)
        if column and len(cells) * cell * cell < 0.6 * column[-1]["area"]:
            break       # a sudden drop: the main mass ended (the flat base of a neck); what goes on is hanging hair
        column.append({"k": k, "area": float(len(cells)) * cell * cell,
                       "wx": float(np.ptp(cells[:, 0]) + 1) * cell, "wy": float(np.ptp(cells[:, 1]) + 1) * cell,
                       "x": float(lo[0] + (cells[:, 0].mean() - 0.5) * cell),
                       "y": float(lo[1] + (cells[:, 1].mean() - 0.5) * cell)})
        prev = blob
        # once past the head and its neck, well into the shoulders: nothing more to learn
        peak = max(peak, column[-1]["area"])
        if valley is None and len(column) > 4 and column[-1]["area"] < 0.6 * peak:
            valley = column[-1]["area"]
        if valley is not None:
            valley = min(valley, column[-1]["area"])
            if column[-1]["area"] > 3 * valley:
                break
    if len(column) < 8:
        return None
    area = np.array([c["area"] for c in column])
    area = np.array([np.median(area[max(0, i - 1):i + 2]) for i in range(len(area))])
    n = len(area)
    pick, found = None, "head"
    whole = None            # the lowest level where the slice is still the whole neck (only for a slanted cut)
    peak = 0.0
    # a head starts as a point at the crown and grows; a body cut off at the neck starts flat, at its full width
    flat_top = column[0]["area"] > 0.5 * area[min(5, n - 1)]
    for i in ([] if flat_top else range(n)):
        peak = max(peak, area[i])
        if area[i] < 0.6 * peak and i >= 4:
            # in the valley after the head: the narrowest level before it widens again (shoulders) or ends
            j, low = i, area[i]
            for m in range(i, n):
                if area[m] < low:
                    j, low = m, area[m]
                if area[m] > 1.6 * low:
                    break
            pick = min(j, n - 3)
            # a head whose neck is cut at a slant: below the highest edge of the cut the slices are only a part of the
            # neck and shrink down to its tip, so the neck is looked for above that edge
            edge = n - 1
            while edge > i and area[edge - 1] > area[edge]:
                edge -= 1
            if edge - 2 > i and area[n - 1] < 0.6 * area[edge]:
                whole = edge - 1
                if j > edge - 2:
                    pick = i + int(np.argmin(area[i:edge - 1]))
            break
    if pick is not None:
        # what was taken for the head must look like one. A body cut off at the neck whose stub ends in a rounded
        # cap reads the same way from the top down (cap, then the chest as the "head", then the waist as the
        # "neck"), but a chest is far wider than it is deep and small next to the whole height.
        top_level = int(np.argmax(area[:pick + 1]))
        wide, deep = column[top_level]["wx"], column[top_level]["wy"]
        if os.environ.get("NECK_DEBUG"):
            print("HEADCHECK wide", round(wide, 3), "deep", round(deep, 3), "height", round(height, 3), "level", top_level, "pick", pick, flush=True)
        if wide > 1.5 * deep and height > 2.2 * wide:
            pick = None
    if pick is None:
        # no head above a neck: a body that ends in a neck stub
        found = "stub"
        width = [c["wx"] for c in column]
        # a rounded cap: the stub starts where it stops growing, and ends where the shoulders begin
        start = next((i for i in range(1, n - 1) if width[i + 1] < 1.06 * width[i]), None)
        end = None if start is None else next((i for i in range(start + 1, n) if width[i] > 1.6 * width[start]), None)
        if not flat_top and end is not None:
            pick = start + (end - start) // 3            # a third of the way down the stub: clear of the cap, above the shoulders
        elif flat_top:
            # the narrowest level of the stub, before it widens into the shoulders
            end = next((i for i in range(1, n) if area[i] > 1.5 * area[0]), min(n, 6))
            pick = int(np.argmin(area[:max(end, 1)]))
        else:
            pick = int(np.argmin(area[2:max(4, int(n * 0.4))])) + 2
    if os.environ.get("NECK_DEBUG"):
        print("COLUMN", [(c["k"], round(float(a_) * 1e4), round(c["x"], 2), round(c["y"], 2)) for c, a_ in zip(column, area)], "pick", pick, flush=True)
    c = column[pick]
    return {"z": float(hi[2] - (c["k"] + 0.5) * thick), "x": c["x"], "y": c["y"],
            "r": float(np.sqrt(area[pick] / np.pi)), "top": float(hi[2]), "found": found,
            "whole": float(hi[2] - (column[n - 1 if whole is None else whole]["k"] + 0.5) * thick)}


def paint_change(px, u, corner):
    """Adds a colour change to a picture under some triangles. px: the picture (rows x columns x 4, changed in place),
    u: the triangles' picture positions (triangles x 3 corners x 2), corner: the change at each corner (triangles x 3
    x rgb). The change is spread over each triangle by points close enough to reach every pixel under it."""
    h, w = px.shape[:2]
    longest = np.abs(u - np.roll(u, 1, 1)).max((1, 2)) * max(w, h)
    spots, value = [], []
    for steps, lo, hi in ((4, -1, 3), (8, 3, 7), (16, 7, 15), (40, 15, 39), (120, 39, 1e9)):
        pick = (longest > lo) & (longest <= hi)
        if not pick.any():
            continue
        shares = np.array([(i, j, steps - i - j) for i in range(steps + 1) for j in range(steps + 1 - i)], np.float32) / steps
        spots.append(np.einsum("sk,tkc->tsc", shares, u[pick]).reshape(-1, 2))
        value.append(np.einsum("sk,tkc->tsc", shares, corner[pick]).reshape(-1, 3))
    if not spots:
        return
    spots, value = np.concatenate(spots), np.concatenate(value)
    x = np.clip((spots[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((spots[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    x0, x1, y0, y1 = max(x.min() - 4, 0), min(x.max() + 5, w), max(y.min() - 4, 0), min(y.max() + 5, h)
    size = (y1 - y0, x1 - x0)
    at = (y - y0) * size[1] + (x - x0)
    hits = np.bincount(at, minlength=size[0] * size[1]).reshape(size).astype(np.float32)
    add = np.stack([np.bincount(at, value[:, a], size[0] * size[1]).reshape(size) for a in range(3)], -1).astype(np.float32)

    def box(a):
        """3 x 3 blur, to fill the pixels between the points"""
        p = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2))
        return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3))

    for _ in range(2):
        add, hits = box(add), box(hits)
    change = add / np.maximum(hits, 1e-6)[..., None] * (hits > 0)[..., None]
    px[y0:y1, x0:x1, :3] = np.clip(px[y0:y1, x0:x1, :3] + change, 0, 1)


def _axes(points, weights=None):
    """The middle of some points and their three main directions, longest first, with the spread along each"""
    w = np.ones(len(points)) if weights is None else weights
    mid = (points * w[:, None]).sum(0) / w.sum()
    d = points - mid
    values, vectors = np.linalg.eigh((d * w[:, None]).T @ d / w.sum())
    order = np.argsort(values)[::-1]
    return mid, vectors[:, order].T, np.sqrt(np.maximum(values[order], 0))


def find_wrist(V, F):
    """Where a hand model ends at the wrist, so it can be put on an arm. The model's long direction runs from the
    wrist to the fingertips; the wrist end is the one that is cut flat or open, or else the rounder one (a wrist is
    round, a palm with fingers is flat and wide). Returns {base: the middle of the wrist end, axis: from the wrist
    towards the fingers, r: the wrist's radius, length: wrist end to fingertips, inset: how far in from the end the
    join line goes by itself}, or None."""
    if len(F) < 20:
        return None
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    normal = np.cross(B - A, C - A)
    area = np.linalg.norm(normal, axis=1) / 2
    ok = area > 1e-14
    if ok.sum() < 20:
        return None
    normal = normal[ok] / (2 * area[ok])[:, None]
    area, mids = area[ok], ((A + B + C) / 3)[ok]
    mid, axes, _ = _axes(mids, area)
    axis = axes[0]
    t = (V - mid) @ axis
    tf = (mids - mid) @ axis
    low, high = t.min(), t.max()
    length = high - low
    if length < 1e-6:
        return None
    # open edges (a hand model that is a shell with a hole at the wrist)
    a, b = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]).astype(np.int64), np.concatenate([F[:, 1], F[:, 2], F[:, 0]]).astype(np.int64)
    key = np.sort(np.minimum(a, b) << 32 | np.maximum(a, b))             # (both ends of an edge in one number)
    once = np.ones(len(key), bool)
    once[1:] &= key[1:] != key[:-1]
    once[:-1] &= key[1:] != key[:-1]
    key = key[once]
    open_t = t[np.stack([key >> 32, key & 0xFFFFFFFF], 1).ravel()]

    def end(sign):
        """How wrist-like this end of the model is"""
        far = (high - t) if sign > 0 else (t - low)            # distance of every point from this end
        far_f = (high - tf) if sign > 0 else (tf - low)
        ring = V[(far > 0.05 * length) & (far < 0.2 * length)]
        if len(ring) < 12:
            return -1.0, None
        _, _, spread = _axes(ring - np.outer((ring - mid) @ axis, axis))
        r = float(np.sqrt(spread[0] * spread[1]) * 1.41)
        flat = area[(far_f < 0.08 * length) & (np.abs(normal @ axis) > 0.9)].sum() / (math.pi * r * r + 1e-12)
        hole = len(open_t) and float((((high - open_t) if sign > 0 else (open_t - low)) < 0.1 * length).mean())
        return 2 * min(flat, 1.0) + spread[1] / (spread[0] + 1e-12) + 2 * hole, min(flat, 1.0)

    (score_high, flat_high), (score_low, flat_low) = end(1), end(-1)
    if score_high > score_low:                                 # the axis must run from the wrist to the fingers
        axis, t, tf, flat = -axis, -t, -tf, flat_high
        low, high = -high, -low
    else:
        flat = flat_low
    # a model cut flat at the wrist: the cut's own direction is truer than the whole hand's long direction
    cap = (tf - low < 0.08 * length) & (normal @ axis < -0.9)
    if flat and flat > 0.5 and cap.sum() >= 3:
        axis = -(normal[cap] * area[cap][:, None]).sum(0)
        axis /= np.linalg.norm(axis)
        t = (V - mid) @ axis
        low, high = t.min(), t.max()
        length = high - low
    near = V[t - low < 0.25 * length]
    if len(near) < 12:
        return None
    # the wrist's radius: the narrowest slice of the first quarter
    best = None
    for k in range(10):
        part = V[(t - low >= k * 0.025 * length) & (t - low < (k + 1) * 0.025 * length)]
        if len(part) < 8:
            continue
        c = part.mean(0)
        off = part - c
        off -= np.outer(off @ axis, axis)
        r = float(np.linalg.norm(off, axis=1).mean())
        if best is None or r < best[0]:
            best = (r, c)
    if best is None:
        return None
    first = V[t - low < 0.06 * length]
    c = first.mean(0)
    base = c + axis * (low - (c - mid) @ axis)
    return {"base": [round(float(v), 5) for v in base], "axis": [round(float(v), 5) for v in axis], "r": round(best[0], 5),
            "length": round(float(length), 5), "inset": round(float(min(0.6 * best[0], 0.12 * length)), 5)}


def find_arm_ends(V):
    """Where a body's arms end, for putting hands on by itself: for each side, the outermost point of the body and
    the limb that ends there. Returns {"left": .., "right": ..} (the body's own left is +x), each {end: the middle of
    the arm's end, axis: the way the arm points, r: its radius just before the end} or None when the outermost part
    is not a limb (arms hanging against the body)."""
    height = V[:, 2].max() - V[:, 2].min()
    found = {}
    for name, side in (("left", 1), ("right", -1)):
        tip = V[np.argmax(V[:, 0] * side)]
        near = V[np.linalg.norm(V - tip, axis=1) < 0.1 * height]
        found[name] = None
        if len(near) < 50:
            continue
        mid, axes, spread = _axes(near)
        axis = axes[0] if (tip - mid) @ axes[0] > 0 else -axes[0]
        if spread[0] < 1.25 * spread[1]:
            continue                                            # a lump, not a limb
        t = (near - mid) @ axis
        ring = near[(t < t.max() - 0.012 * height) & (t > t.max() - 0.035 * height)]
        if len(ring) < 12:
            continue
        c = ring.mean(0)
        off = ring - c
        off -= np.outer(off @ axis, axis)
        end = c + axis * (t.max() - (c - mid) @ axis)
        found[name] = {"end": [round(float(v), 5) for v in end], "axis": [round(float(v), 5) for v in axis],
                       "r": round(float(np.linalg.norm(off, axis=1).mean()), 5)}
    return found
