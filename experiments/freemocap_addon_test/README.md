# Rigging a real human figure with FreeMoCap's own Blender addon

## Why this exists

`experiments/freemocap_3d_test/` proved real 3D triangulation works, but the
result was a bare stick figure (spheres + cylinders). FreeMoCap ships its own
Blender addon (`ajc27_freemocap_blender_addon`, pip dependency of the main
`freemocap` package, source at
[freemocap/freemocap_blender_addon](https://github.com/freemocap/freemocap_blender_addon))
that rigs a proper skeleton mannequin ("Skelly") onto tracked 3D data. This
experiment feeds our own triangulated data into that addon instead of writing
our own rigging code — reusing the real pipeline this whole POC is evaluating,
rather than reinventing armature/skinning logic.

## The hard part: matching FreeMoCap's exact input format

The addon isn't a general-purpose "give me any 3D points" tool — it expects a
specific recording-folder layout matching FreeMoCap's own capture pipeline
output. Rather than guess, pip-installed the exact pinned version
(`ajc27_freemocap_blender_addon==2026.04.1039`, matching
`freemocap/pyproject.toml`) into a Python 3.10 venv (the addon requires
`>=3.10,<3.13`; our other experiments use 3.13) and read its actual source
(`data_models/freemocap_data/helpers/freemocap_data_paths.py`,
`freemocap_component_data.py`, `mediapipe_names/mediapipe_trajectory_names.py`)
to confirm the exact requirements rather than trusting secondhand summaries
(worth noting: an initial web-research summary of this was wrong in a similar
way for a different dataset earlier this session — reading the real source was
the right call).

Required folder structure (`FreemocapDataPaths.from_recording_folder`):
```
<recording_folder>/output_data/
  mediapipe_body_3d_xyz.npy               (numFrames, 33, 3) -- MediaPipe's 33-point body order, millimeters
  mediapipe_right_hand_3d_xyz.npy         (numFrames, 21, 3)
  mediapipe_left_hand_3d_xyz.npy          (numFrames, 21, 3)
  mediapipe_face_3d_xyz.npy               (numFrames, 478, 3)
  center_of_mass/mediapipe_total_body_center_of_mass_xyz.npy   (numFrames, 3)
  center_of_mass/mediapipe_segmentCOM_frame_joint_xyz.npy      (existence-checked only, content unused)
  raw_data/mediapipe_3dData_numFrames_numTrackedPoints_reprojectionError.npy  (numFrames, 553 = 33+21+21+478)
```
All required files must *exist* even if we have no real data for them — the
addon's loader raises `FileNotFoundError` on any missing path.

## What we had vs. what was needed

We only tracked **17 COCO-format body joints** with YOLO (no fingers, no
face/eye detail) — a real mismatch with MediaPipe's 33-point body model plus
separate 21-point hand and 478-point face models. `export_freemocap_format.py`
bridges this:

- **Direct mapping** for the 15 joints that exist in both (nose, ears,
  shoulders, elbows, wrists, hips, knees, ankles).
- **Approximated** for MediaPipe body points we have no tracked equivalent
  for: eye inner/outer corners (offset from our single tracked eye point),
  mouth corners (offset from nose), and the finger points that exist *on the
  33-point body array itself* (pinky/index/thumb — offset from wrist). Small
  nonzero offsets, not real tracked positions.
- **Hands and face npy files**: all zeros. We have no finger or face
  tracking at all; the addon just needs the files to exist.
- **Reprojection error**: all zeros. We didn't compute real per-joint
  reprojection error in `triangulate.py`; the addon only requires the array
  isn't all-NaN, not that it's accurate.
- **Heel/foot_index**: offset from the ankle along the raw horizontal axis
  (not a duplicate) — see the bug below for why this mattered.
- **Missing frames** (our triangulation had ~97% coverage, not 100%):
  linearly interpolated across time per joint per axis before export. The
  addon has no tolerance for gaps.

## A real bug caught by actually running it, not just matching the schema

First run got most of the way through (FBX export succeeded, ground plane
created) then crashed during BVH export:
```
ValueError: Matrix.invert(ed): matrix does not have an inverse
```
Root cause: several of the approximated MediaPipe points (`left_eye_inner` /
`left_eye` / `left_eye_outer` all set to the exact same position; mouth
corners duplicating nose exactly; finger points duplicating the wrist
exactly) produced **zero-length bones** in the rig — two joints at the exact
same position. A bone with zero length has an undefined direction, which
produces a singular pose matrix that `Matrix.inverted()` can't handle.

Fix: gave each approximated point a small, distinct, nonzero offset instead
of an exact duplicate (see `approx_map` in `export_freemocap_format.py`) —
anatomically arbitrary, but structurally valid. Re-ran end to end
successfully afterward: `Adding Skelly mesh!!! :D`, FBX export, BVH export
(1109 frames), `.blend` saved.

**Lesson for `IMPLEMENTATION_PLAN.md`'s Phase 4 (real capture)**: this class of
bug only shows up when the addon actually tries to build a rig, not from
schema/shape validation — matching array shapes correctly is necessary but
not sufficient. Worth remembering if a future real capture session ever
produces degenerate/duplicate tracked points (e.g. a tracker losing a joint
and holding its last known position exactly, colliding with a neighboring
joint) — same failure mode could recur.

## Non-fatal issues seen (didn't block the result)

- `Failed to create cameras: cannot import name 'export_profiles' from
  ...video_config` — a version-compatibility gap in this addon build when no
  camera/video data is present (we didn't supply `synchronized_videos/` or a
  calibration toml). Camera/background-plane setup was skipped; the tracked
  figure itself was unaffected.
- `The vertex group 'pelvis_end' does not exist.` (x2) and `'Scene' object has
  no attribute 'freemocap_properties'` — minor warnings from optional
  secondary features, didn't stop the main export.

## Result

`mannequin_output.blend`: FreeMoCap's actual "Skelly" anatomical skeleton mesh
(not our own stick-figure hack), properly rigged, standing correctly grounded
on a checkerboard ground plane, animated across all 1108 frames from the same
triangulated data used in `freemocap_3d_test/`. Rendered 3 preview angles
headlessly before opening interactively — recognizable, correctly-posed human
figure with real depth from every angle.

## Reproducing

```
cd experiments/freemocap_addon_test
~/.pyenv/versions/3.10.13/bin/python3.10 -m venv .venv   # addon requires Python >=3.10,<3.13
.venv/bin/pip install ajc27_freemocap_blender_addon==2026.04.1039 numpy

python3 export_freemocap_format.py ../freemocap_3d_test/triangulated_3d.json recording_folder

# install the addon into Blender (reuses FreeMoCap's own install script directly --
# no need to pip-install the full freemocap package, this script only needs bpy)
ADDON_ROOT=.venv/lib/python3.10/site-packages/ajc27_freemocap_blender_addon
INSTALL_SCRIPT=../../freemocap/freemocap/core_processes/export_data/blender_stuff/export_to_blender/methods/ajc_addon/install/bpy_install_addon.py
/Applications/Blender.app/Contents/MacOS/Blender --background --python "$INSTALL_SCRIPT" -- "$ADDON_ROOT" ajc27_freemocap_blender_addon

# run the addon against our data (also reuses FreeMoCap's own script)
RUN_SCRIPT=../../freemocap/freemocap/core_processes/export_data/blender_stuff/export_to_blender/methods/ajc_addon/run_simple.py
/Applications/Blender.app/Contents/MacOS/Blender --background --python "$RUN_SCRIPT" -- recording_folder mannequin_output.blend

open -a Blender mannequin_output.blend
```

Generated data, the venv, model weights, and the `.blend`/preview files are
not committed (see `.gitignore`) — only the conversion script and this
write-up. `render_preview.py` is copied from `../freemocap_3d_test/` (same
headless-preview-angle sanity check).

## What this does and doesn't prove

**Does prove**: our tracking pipeline's output can be reshaped to drive
FreeMoCap's real Blender addon and produce an actual rigged human figure, not
just an abstract stick figure — and that this integration path works even
without using FreeMoCap's own capture/GUI at all. Also surfaced a real bug
class (degenerate/duplicate points → singular bone matrices) worth remembering
for real capture sessions.

**Doesn't prove**: quality of the *approximated* portions (face, fingers,
heel/toe) — those are structurally-valid placeholders, not real tracked data,
and would look wrong under scrutiny (e.g. fingers won't move at all, since
hand data is all zeros). Also doesn't test anything about the two-person
occlusion problem — like `freemocap_3d_test/`, this is single-person data.
