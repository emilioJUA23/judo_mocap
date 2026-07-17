"""
Render the RAW triangulated 3D joint points directly (no export_freemocap_format.py,
no ajc27_freemocap_blender_addon processing at all -- no recentering, no rigid-bone
enforcement, no heel/toe placeholder synthesis, no rig binding) as plain spheres in
Blender. Diagnostic: if these raw points already look upside-down, the bug is in our
triangulation/coordinate handling. If they look right-side-up here, the bug is
introduced somewhere inside the addon's processing pipeline.

Usage: blender --background --python render_raw_points.py -- \
    <triangulated_person.json> <frame_idx> <out_prefix>
"""
import json
import sys

import bpy
import mathutils

JOINT_COLORS = {
    "nose": (1, 1, 1), "left_ear": (1, 1, 1), "right_ear": (1, 1, 1),
    "left_shoulder": (1, 0.5, 0), "right_shoulder": (1, 0.5, 0),
    "left_elbow": (1, 0.8, 0), "right_elbow": (1, 0.8, 0),
    "left_wrist": (1, 1, 0), "right_wrist": (1, 1, 0),
    "left_hip": (0, 1, 0), "right_hip": (0, 1, 0),
    "left_knee": (0, 0.5, 1), "right_knee": (0, 0.5, 1),
    "left_ankle": (1, 0, 0), "right_ankle": (1, 0, 0),
}


def look_at(obj, target):
    direction = target - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def make_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.0
    return mat


def main(json_path, frame_idx, out_prefix):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(bpy.types, "BLENDER_EEVEE_NEXT") else "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480

    with open(json_path) as f:
        data = json.load(f)
    frame = data["frames"][frame_idx]
    if not frame:
        print(f"frame {frame_idx} has no data")
        return

    points = []
    for jname, xyz in frame.items():
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=xyz)
        sphere = bpy.context.active_object
        color = JOINT_COLORS.get(jname, (0.7, 0.7, 0.7))
        sphere.data.materials.append(make_material(f"mat_{jname}", color))
        points.append(mathutils.Vector(xyz))

    centroid = sum(points, mathutils.Vector((0, 0, 0))) / len(points)
    print(f"centroid: {tuple(round(v, 2) for v in centroid)}")

    sun_data = bpy.data.lights.new("sun", type="SUN")
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.location = centroid + mathutils.Vector((2, -2, 2))

    # Try camera views along each axis pair so we don't have to guess which
    # axis is "up" in this raw coordinate frame ahead of time.
    offset = 2.5
    views = {
        "from_plusY": centroid + mathutils.Vector((0, offset, 0)),
        "from_minusZ": centroid + mathutils.Vector((0, 0, -offset)),
        "from_plusZ": centroid + mathutils.Vector((0, 0, offset)),
        "diag": centroid + mathutils.Vector((offset, -offset, offset)),
    }
    for name, cam_loc in views.items():
        cam_data = bpy.data.cameras.new(f"cam_{name}")
        cam_obj = bpy.data.objects.new(f"cam_{name}", cam_data)
        scene.collection.objects.link(cam_obj)
        cam_obj.location = cam_loc
        look_at(cam_obj, centroid)
        scene.camera = cam_obj
        scene.render.filepath = f"{out_prefix}_{name}.png"
        bpy.ops.render.render(write_still=True)
        print(f"rendered {out_prefix}_{name}.png")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    main(argv[0], int(argv[1]), argv[2])
