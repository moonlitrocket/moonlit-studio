# Moonlit Studio: turns an uploaded model (GLB, FBX or OBJ, with its texture pictures next to it) into one plain
# GLB the web page can show and join.py can work on.
# blender -b --factory-startup --python prepare.py -- <model file> <out.glb>
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_lib as L

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)

L.step("Reading the model")
model = L.one_mesh(L.import_file(src), "Model")

# an FBX or OBJ often comes with its pictures as loose files: connect the ones the importer did not find
folder = os.path.dirname(src)
pictures = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]


def find_picture(kind):
    tags = ("_normal", "_metallic", "_roughness")
    for f in sorted(pictures, key=len):
        low = os.path.splitext(f)[0].lower()
        if kind == "base" and not low.endswith(tags):
            return os.path.join(folder, f)
        if kind != "base" and low.endswith("_" + kind):
            return os.path.join(folder, f)
    return None


for mat in model.data.materials:
    if not mat:
        continue
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        continue
    nodes, links = mat.node_tree.nodes, mat.node_tree.links

    def connect(kind, socket, data=False):
        if bsdf.inputs[socket].is_linked:
            return
        path = find_picture(kind)
        if not path:
            return
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(path)
        if data:
            tex.image.colorspace_settings.name = "Non-Color"
        if kind == "normal":
            bump = nodes.new("ShaderNodeNormalMap")
            links.new(tex.outputs[0], bump.inputs["Color"])
            links.new(bump.outputs[0], bsdf.inputs[socket])
        else:
            links.new(tex.outputs[0], bsdf.inputs[socket])

    connect("base", "Base Color")
    connect("roughness", "Roughness", True)
    connect("metallic", "Metallic", True)
    connect("normal", "Normal", True)

model.data.shade_smooth()
V = L.coords(model)
model.data.calc_loop_triangles()
info = {
    "triangles": len(model.data.loop_triangles),
    "size": [round(float(v), 4) for v in (V.max(0) - V.min(0))],
    "textured": any(L.base_node(m) is not None for m in model.data.materials),
    "low": [round(float(v), 5) for v in V.min(0)],
    "high": [round(float(v), 5) for v in V.max(0)],
    "neck": L.find_neck(V, L.triangles(model)),      # where the neck is (Blender axes, Z up), for the page's automatic placing
    "wrist": L.find_wrist(V, L.triangles(model)),    # a hand model's wrist end
    "arms": L.find_arm_ends(V),                      # a body's arm ends
}
L.step("Saving")
L.export_glb(model, out)
print("RESULT " + json.dumps(info), flush=True)
