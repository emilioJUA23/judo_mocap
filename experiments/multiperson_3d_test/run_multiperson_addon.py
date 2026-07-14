"""
Test whether ajc27_freemocap_blender_addon can hold two people's rigs in one
Blender scene.

The addon's own top-level entrypoint (`ajc27_run_as_main_function` in
main.py) calls `clear_scene()` -- "Scorch the earth \\o/", deletes every
object, purges orphans, clears the freemocap `data_parent_collection` --
before every single load. Calling that entrypoint twice would delete the
first person before adding the second. This script bypasses that by calling
`MainController(...).load_data()` directly (the same call the entrypoint
makes internally) and only clearing the scene once, before the first person.

Whether this actually works depends on internals we can't be 100% sure of
without running it: MainController does namespace its top-level objects by
recording folder name (verified from source), but some object names deeper
in the pipeline are not obviously namespaced (e.g. a log during single-person
testing showed the *armature datablock* itself named literally "root_bone",
not "<recording_name>_root_bone") -- if that's actually hardcoded rather than
auto-uniquified by Blender, the second person's armature data could silently
overwrite/reuse the first person's.

Usage: blender --background --python run_multiperson_addon.py -- \
    <person0_recording_path> <person1_recording_path> <output_blend_path>
"""
import sys


def run(person0_path: str, person1_path: str, output_blend_path: str):
    from ajc27_freemocap_blender_addon.core_functions.main_controller import MainController
    from ajc27_freemocap_blender_addon.core_functions.setup_scene.clear_scene import clear_scene
    from ajc27_freemocap_blender_addon.data_models.parameter_models.load_parameters_config import (
        load_default_parameters_config,
    )

    config = load_default_parameters_config()

    clear_scene()

    print(f"\n=== Loading person 0 from {person0_path} ===\n")
    controller0 = MainController(
        recording_path=person0_path, blend_file_path=output_blend_path, config=config
    )
    controller0.load_data()  # saves the blend file at the end

    print(f"\n=== Loading person 1 from {person1_path} (scene NOT cleared) ===\n")
    controller1 = MainController(
        recording_path=person1_path, blend_file_path=output_blend_path, config=config
    )
    controller1.load_data()  # saves again, should now contain both people

    print("\n=== Done. Checking what's actually in the scene... ===\n")
    import bpy
    armatures = [obj.name for obj in bpy.data.objects if obj.type == "ARMATURE"]
    meshes = [obj.name for obj in bpy.data.objects if obj.type == "MESH"]
    armature_datablocks = list(bpy.data.armatures.keys())
    print(f"Armature objects: {armatures}")
    print(f"Armature datablocks: {armature_datablocks}")
    print(f"Mesh objects ({len(meshes)} total): {meshes[:20]}{'...' if len(meshes) > 20 else ''}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    run(argv[0], argv[1], argv[2])
