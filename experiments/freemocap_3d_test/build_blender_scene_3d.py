"""
Build a Blender scene from genuinely triangulated 3D joint positions
(triangulate.py output) -- unlike the judo experiments' flat/depth-less
hack, every joint here has real X, Y, Z from calibrated multi-view
triangulation, so the resulting animation has actual depth and can be
orbited freely.

Coordinates are in the calibration file's units (millimeters, per FreeMoCap
convention) and get scaled to meters. Axis orientation is whatever the
calibration's world frame happens to be (cam_0 at the origin) -- may need a
root rotation if "up" doesn't land on Blender's Z; this script prints the
raw coordinate ranges so that can be checked.

Run headless: blender --background --python build_blender_scene_3d.py -- <in.json> <out.blend>
"""
import json
import math
import sys

import bmesh
import bpy

SKELETON = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_shoulder", "nose"), ("right_shoulder", "nose"),
]

COLOR = (0.2, 0.7, 1.0, 1.0)
SCALE = 1.0 / 1000.0  # mm -> m


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block_type in (bpy.data.meshes, bpy.data.materials):
        for block in list(block_type):
            if block.users == 0:
                block_type.remove(block)


def make_material(name, color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
    mat.diffuse_color = color
    return mat


def make_joint_sphere(name, material):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    return obj


def make_bone_cylinder(name, material, head_obj, tail_obj):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.015, depth=1.0, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = (math.radians(90), 0, 0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for v in bm.verts:
        v.co.y += 0.5
    bm.to_mesh(obj.data)
    bm.free()

    obj.data.materials.append(material)

    copy_loc = obj.constraints.new("COPY_LOCATION")
    copy_loc.target = head_obj

    stretch = obj.constraints.new("STRETCH_TO")
    stretch.target = tail_obj
    stretch.rest_length = 1.0
    stretch.volume = "NO_VOLUME"
    return obj


def build(json_path, blend_out_path):
    with open(json_path) as f:
        data = json.load(f)

    joint_names = data["joint_names"]
    frames = data["frames"]

    # Report raw coordinate ranges so axis orientation can be sanity-checked.
    import statistics
    for axis_idx, axis_name in enumerate("xyz"):
        vals = [f[j][axis_idx] for f in frames for j in f]
        print(f"axis {axis_name}: min={min(vals):.0f} max={max(vals):.0f} range={max(vals)-min(vals):.0f}mm")

    clear_scene()

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(frames) - 1
    scene.render.fps = 30

    # ground reference plane at approx foot level (min of ankle Z after remap)
    ankle_zs = [
        -f["left_ankle"][1] * SCALE for f in frames if "left_ankle" in f
    ] + [-f["right_ankle"][1] * SCALE for f in frames if "right_ankle" in f]
    floor_z = min(ankle_zs) if ankle_zs else 0.0
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, floor_z))
    ground = bpy.context.object
    ground.name = "ground_reference"
    ground.data.materials.append(make_material("mat_ground", (0.75, 0.72, 0.6, 1.0)))

    mat = make_material("mat_person", COLOR)
    joint_objs = {}
    for jname in set(j for f in frames for j in f) | set(
        n for pair in SKELETON for n in pair
    ):
        joint_objs[jname] = make_joint_sphere(f"joint_{jname}", mat)

    for head_name, tail_name in SKELETON:
        make_bone_cylinder(
            f"bone_{head_name}_{tail_name}", mat, joint_objs[head_name], joint_objs[tail_name]
        )

    for frame_idx, frame_data in enumerate(frames):
        if not frame_data:
            continue
        scene.frame_set(frame_idx)
        for jname, xyz in frame_data.items():
            if jname not in joint_objs:
                continue
            x, y, z = xyz
            # Calibration's Y axis is vertical but increases *downward*
            # (confirmed: nose is ~1665mm lower in raw Y than ankle, the
            # opposite of physically up) -- negate it into Blender's Z-up
            # convention. X/Z (raw) become Blender's horizontal X/Y, order
            # arbitrary since either can be orbited to in the viewport.
            obj = joint_objs[jname]
            obj.location = (x * SCALE, z * SCALE, -y * SCALE)
            obj.keyframe_insert(data_path="location", frame=frame_idx)

    scene.frame_set(0)
    bpy.ops.wm.save_as_mainfile(filepath=blend_out_path)
    print(f"saved {blend_out_path}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    build(argv[0], argv[1])
