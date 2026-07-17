"""Render an animated turntable-ish preview video of the built multi-person scene."""
import sys
import bpy
import mathutils


def look_at(obj, target):
    direction = target - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def render(blend_path, frame_start, frame_end, cam_loc, out_path, res_x=640, res_y=480, fps=20):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene

    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(bpy.types, "BLENDER_EEVEE_NEXT") else "BLENDER_EEVEE"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.fps = fps
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    sun_data = bpy.data.lights.new("sun", type="SUN")
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.location = (2, -2, 4)

    center = mathutils.Vector((0, 0, 1))
    cam_data = bpy.data.cameras.new("preview_cam")
    cam_obj = bpy.data.objects.new("preview_cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = mathutils.Vector(cam_loc)
    look_at(cam_obj, center)
    scene.camera = cam_obj

    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_path  # out_path is a frame-numbered prefix, e.g. .../frames/frame_

    bpy.ops.render.render(animation=True)
    print(f"rendered PNG sequence to {out_path}#####.png")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    blend_path, out_path = argv[0], argv[-1]
    frame_start, frame_end = int(argv[1]), int(argv[2])
    cam_loc = tuple(float(v) for v in argv[3:6])
    render(blend_path, frame_start, frame_end, cam_loc, out_path)
