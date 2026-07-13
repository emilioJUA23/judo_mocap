"""
Build a Blender scene from the exported YOLO 2D keypoint JSON.

IMPORTANT CAVEAT: this is monocular 2D data (pixel x, y per joint, no depth).
Every joint is placed on a single flat plane (Blender Y=0) -- this is a
depth-less visualization to sanity-check the tracked motion, not a real 3D
reconstruction. Real 3D requires FreeMoCap's calibrated multi-camera
triangulation pipeline (see IMPLEMENTATION_PLAN.md), which this experiment
does not attempt.

Each joint is a small sphere (Empty-like mesh), keyframed per frame from the
JSON. Frames where a joint wasn't detected are simply not keyframed, so
Blender interpolates across the gap. "Bones" between connected joints are
cylinders that automatically track between two joint spheres via Copy
Location + Stretch To constraints (a standard driver-free Blender rigging
technique), so they never need their own keyframes.

Run headless: blender --background --python build_blender_scene.py -- <in.json> <out.blend>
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

# Palette assigned to whatever track IDs actually appear in the JSON (not
# hardcoded to 2 people): if ByteTrack loses and reacquires a person mid-clip,
# that shows up as a *new* ID here, which is deliberate -- it makes identity
# switches visible as a skeleton "changing color" instead of hiding them.
COLOR_PALETTE = [
    (0.9, 0.15, 0.9, 1.0),    # magenta
    (1.0, 0.55, 0.0, 1.0),    # orange
    (0.0, 0.85, 0.85, 1.0),   # cyan
    (0.95, 0.95, 0.0, 1.0),   # yellow
    (0.2, 0.9, 0.2, 1.0),     # green
]

PIXELS_PER_METER = 400.0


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


def pixel_to_scene(x, y, width, height):
    sx = (x - width / 2.0) / PIXELS_PER_METER
    sz = (height / 2.0 - y) / PIXELS_PER_METER
    return (sx, 0.0, sz)


def make_joint_sphere(name, material):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.035, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    return obj


def make_bone_cylinder(name, material, head_obj, tail_obj):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.018, depth=1.0, location=(0, 0, 0))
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

    width, height = data["image_width"], data["image_height"]
    joint_names = data["keypoint_names"]
    frames = data["frames"]

    all_ids = sorted({pid for f in frames for pid in f.keys()}, key=int)
    person_colors = {
        pid: COLOR_PALETTE[i % len(COLOR_PALETTE)] for i, pid in enumerate(all_ids)
    }
    print(f"track IDs found: {all_ids}")

    clear_scene()

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(frames) - 1
    scene.render.fps = 25

    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0.6, -1.2))
    ground = bpy.context.object
    ground.name = "ground_reference"
    ground.data.materials.append(make_material("mat_ground", (0.75, 0.72, 0.6, 1.0)))

    for person_id, color in person_colors.items():
        mat = make_material(f"mat_person_{person_id}", color)
        joint_objs = {}
        for jname in joint_names:
            joint_objs[jname] = make_joint_sphere(f"P{person_id}_{jname}", mat)

        for head_name, tail_name in SKELETON:
            make_bone_cylinder(
                f"P{person_id}_bone_{head_name}_{tail_name}",
                mat,
                joint_objs[head_name],
                joint_objs[tail_name],
            )

        for frame_idx, frame_data in enumerate(frames):
            joints = frame_data.get(person_id)
            if not joints:
                continue
            scene.frame_set(frame_idx)
            for j_idx, jname in enumerate(joint_names):
                x, y, conf = joints[j_idx]
                if conf <= 0.1 or (x == 0 and y == 0):
                    continue
                obj = joint_objs[jname]
                obj.location = pixel_to_scene(x, y, width, height)
                obj.keyframe_insert(data_path="location", frame=frame_idx)

    scene.frame_set(0)
    bpy.ops.wm.save_as_mainfile(filepath=blend_out_path)
    print(f"saved {blend_out_path}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    build(argv[0], argv[1])
