"""
Build an interactive Blender scene of the RAW triangulated 3D joint points
for both people, animated across all frames -- no export_freemocap_format.py,
no addon processing, no rig. Just the DLT triangulation output as spheres you
can scrub through and orbit yourself, to sanity-check orientation live rather
than guessing from a handful of static rendered angles.

Usage: blender --background --python build_raw_points_scene.py -- \
    <person0.json> <person1.json> <output.blend>
"""
import json
import sys

import bpy
import mathutils

PERSON_COLORS = [(1, 0.55, 0.1), (0.15, 0.55, 1)]  # bones: person0 orange, person1 blue

JOINT_COLORS = {
    "nose": (1, 1, 1), "left_eye": (1, 1, 1), "right_eye": (1, 1, 1),
    "left_ear": (0.85, 0.85, 0.85), "right_ear": (0.85, 0.85, 0.85),
    "left_shoulder": (1, 0.5, 0), "right_shoulder": (1, 0.5, 0),
    "left_elbow": (1, 0.8, 0), "right_elbow": (1, 0.8, 0),
    "left_wrist": (1, 1, 0), "right_wrist": (1, 1, 0),
    "left_hip": (0, 1, 0), "right_hip": (0, 1, 0),
    "left_knee": (0, 0.5, 1), "right_knee": (0, 0.5, 1),
    "left_ankle": (1, 0, 0), "right_ankle": (1, 0, 0),
}

SKELETON = [
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"),
    ("right_ankle", "right_knee"), ("right_knee", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"), ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_eye", "left_ear"), ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"), ("right_ear", "right_shoulder"),
]


def make_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.5
    return mat


def main(person_json_paths, output_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(bpy.types, "BLENDER_EEVEE_NEXT") else "BLENDER_EEVEE"

    people_frames = []
    for path in person_json_paths:
        with open(path) as f:
            people_frames.append(json.load(f)["frames"])
    num_frames = min(len(fr) for fr in people_frames)
    scene.frame_start = 0
    scene.frame_end = num_frames - 1

    joint_names = set()
    for frames in people_frames:
        for fr in frames:
            if fr:
                joint_names.update(fr.keys())
    joint_names = sorted(joint_names)

    joint_mats = {jname: make_material(f"mat_joint_{jname}", JOINT_COLORS.get(jname, (0.7, 0.7, 0.7)))
                  for jname in joint_names}

    spheres = {}  # (person_idx, joint_name) -> object
    bones = {}  # (person_idx, jointA, jointB) -> object
    for person_idx, color in enumerate(PERSON_COLORS):
        bone_mat = make_material(f"mat_person{person_idx}_bone", color)
        for jname in joint_names:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.035, location=(0, 0, 0))
            sphere = bpy.context.active_object
            sphere.name = f"p{person_idx}_{jname}"
            sphere.data.materials.append(joint_mats[jname])  # colored by joint type
            spheres[(person_idx, jname)] = sphere

        for a, b in SKELETON:
            # Default cylinder is built along local Z with depth=1; each
            # frame we point local Z from joint A to joint B and scale.z to
            # the distance between them, so it reads as a bone segment.
            bpy.ops.mesh.primitive_cylinder_add(radius=0.018, depth=1, location=(0, 0, 0))
            cyl = bpy.context.active_object
            cyl.name = f"p{person_idx}_bone_{a}_{b}"
            cyl.data.materials.append(bone_mat)  # colored by person
            bones[(person_idx, a, b)] = cyl

    for frame_idx in range(num_frames):
        for person_idx, frames in enumerate(people_frames):
            fr = frames[frame_idx] if frame_idx < len(frames) else None
            for jname in joint_names:
                sphere = spheres[(person_idx, jname)]
                if fr and jname in fr:
                    sphere.location = fr[jname]
                    sphere.hide_render = False
                    sphere.hide_viewport = False
                else:
                    sphere.hide_render = True
                    sphere.hide_viewport = True
                sphere.keyframe_insert(data_path="location", frame=frame_idx)
                sphere.keyframe_insert(data_path="hide_render", frame=frame_idx)
                sphere.keyframe_insert(data_path="hide_viewport", frame=frame_idx)

            for a, b in SKELETON:
                cyl = bones[(person_idx, a, b)]
                if fr and a in fr and b in fr:
                    pa = mathutils.Vector(fr[a])
                    pb = mathutils.Vector(fr[b])
                    direction = pb - pa
                    length = direction.length
                    if length > 1e-6:
                        cyl.location = (pa + pb) / 2
                        cyl.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
                        cyl.scale = (1, 1, length)
                        cyl.hide_render = False
                        cyl.hide_viewport = False
                    else:
                        cyl.hide_render = True
                        cyl.hide_viewport = True
                else:
                    cyl.hide_render = True
                    cyl.hide_viewport = True
                cyl.keyframe_insert(data_path="location", frame=frame_idx)
                cyl.keyframe_insert(data_path="rotation_euler", frame=frame_idx)
                cyl.keyframe_insert(data_path="scale", frame=frame_idx)
                cyl.keyframe_insert(data_path="hide_render", frame=frame_idx)
                cyl.keyframe_insert(data_path="hide_viewport", frame=frame_idx)

    sun_data = bpy.data.lights.new("sun", type="SUN")
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.location = (2, -2, 2)

    def look_at(obj, target):
        direction = target - obj.location
        rot_quat = direction.to_track_quat("-Z", "Y")
        obj.rotation_euler = rot_quat.to_euler()

    cam_data = bpy.data.cameras.new("cam_main")
    cam_obj = bpy.data.objects.new("cam_main", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = mathutils.Vector((3, -3, 2))
    look_at(cam_obj, mathutils.Vector((0, 0, 0)))
    scene.camera = cam_obj

    # Default "Solid" viewport shading ignores material colors entirely --
    # everything looks grey until you manually switch modes. Set every 3D
    # viewport to "Material Preview" so the colors are visible the moment
    # the file opens, no manual step needed. Iterate bpy.data.screens (the
    # layouts actually saved into the .blend), not window_manager.windows --
    # running with --background has no live windows to iterate at all.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"

    bpy.ops.wm.save_as_mainfile(filepath=output_path)
    print(f"saved scene to {output_path} ({num_frames} frames, {len(joint_names)} joints x 2 people)")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    main([argv[0], argv[1]], argv[2])
