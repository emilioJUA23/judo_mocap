"""Render a couple of preview angles of a built scene to sanity-check orientation."""
import math
import sys

import bpy


def look_at(obj, target):
    direction = target - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def render(blend_path, frame, out_prefix):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene
    scene.frame_set(frame)

    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(bpy.types, "BLENDER_EEVEE_NEXT") else "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480

    sun_data = bpy.data.lights.new("sun", type="SUN")
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.location = (2, -2, 4)

    import mathutils
    center = mathutils.Vector((0, 0, 1))

    views = {
        "front": mathutils.Vector((0, -4, 1.2)),
        "side": mathutils.Vector((4, 0, 1.2)),
        "three_quarter": mathutils.Vector((3, -3, 1.8)),
    }

    for name, cam_loc in views.items():
        cam_data = bpy.data.cameras.new(f"cam_{name}")
        cam_obj = bpy.data.objects.new(f"cam_{name}", cam_data)
        scene.collection.objects.link(cam_obj)
        cam_obj.location = cam_loc
        look_at(cam_obj, center)
        scene.camera = cam_obj
        scene.render.filepath = f"{out_prefix}_{name}.png"
        bpy.ops.render.render(write_still=True)
        print(f"rendered {out_prefix}_{name}.png")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    render(argv[0], int(argv[1]), argv[2])
