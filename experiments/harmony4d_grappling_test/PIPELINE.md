# Multi-camera → 3D render pipeline

Operating manual for turning synchronized multi-camera footage of two people
into a rigged Blender animation. Written from what actually worked (and
didn't) across the Harmony4D `040_grappling2` tests in this folder — meant
to be reusable as-is for the next sequence/dataset, and eventually as the
basis for a Claude skill. Every step names the actual script to run.

## Prerequisites

- Synchronized multi-camera video of a scene with N people (this pipeline
  is built around N=2, "two-person contact" — grappling, judo, etc.).
- Camera calibration (intrinsics + extrinsics) per camera, in *some*
  machine-readable form (Harmony4D: a FiftyOne `samples.json`; your own
  capture: a Charuco-derived calibration TOML/JSON).
- `.venv` with `ultralytics`, `opencv-python`, `numpy` — symlink or copy from
  an existing experiment folder rather than rebuilding (see
  `freemocap_3d_test/.venv`).
- Blender installed at `/Applications/Blender.app` with
  `ajc27_freemocap_blender_addon` already installed into it (one-time setup,
  see `freemocap_addon_test/README.md`).

## Phase 1: Get footage and pick cameras

1. **Download the sequence's camera videos.** Verify genuine hardware sync
   before doing anything else: `ffprobe` every camera's frame count,
   duration, and fps — they must match exactly. If a download comes back
   corrupted (`moov atom not found`), just re-download that one file.
2. **Pick which cameras to use.** More cameras = better triangulation
   coverage (fewer frames with zero usable views) at the cost of more
   false-positive contamination to filter later (see Phase 3). For a subset,
   balance:
   - **Angular spread**: compute each camera's world position from its
     extrinsics (`C = -Rᵀt`), then azimuth `atan2(C_z, C_x)` (or whichever
     two axes are the ground plane — check camera position variance per axis
     first; the axis with the *smallest* variance across cameras is usually
     vertical, see Phase 5 for why this matters). Pick cameras spread evenly
     around the ring, not clustered.
   - **Reliability**: run `compute_reliability.py` (needs 2D tracking done
     first, so this is really a Phase-2.5 step) — flags a camera as
     unreliable at any frame within an N-frame window of an unstable
     detection count (not exactly 2 people). Cameras that never once hit a
     stable window are usually seeing background clutter constantly (see
     Phase 3) and are worth deprioritizing, though not necessarily excluding
     — see Phase 4's human review, which handles this better than exclusion.

## Phase 2: 2D pose tracking

For each chosen camera:

- **`export_keypoints.py <video> <out.json>`** — YOLO11-pose + ByteTrack,
  writes raw per-frame `{track_id: [[x,y,conf], ...]}` keypoints. This is
  what triangulation actually consumes.
- **`track_2person_yolo.py <video> <out_tracked.mp4>`** — same tracking, but
  also burns in the skeleton + track ID + frame number as an annotated
  video, for Phase 4's human review. Re-encode the output to H.264
  (`ffmpeg -c:v libx264 -crf 20 -pix_fmt yuv420p`) before opening — the raw
  `mp4v` output from `cv2.VideoWriter` is huge and not reliably playable in
  standard video apps.
- **`run_all_tracking.py [max_workers]`** — runs `track_2person_yolo.py`
  across all cameras with real concurrency control. **Do not** try to
  throttle parallel YOLO jobs with bash job control (`jobs -r` + `wait -n`)
  — it doesn't reliably limit concurrency in a non-interactive shell,
  confirmed the hard way (20 cameras launched simultaneously, machine
  dropped to ~140MB free memory). Use this script's `ThreadPoolExecutor`
  approach instead, which genuinely caps concurrency via blocking
  `subprocess.run` calls in a fixed-size thread pool.

## Phase 3: Sanity-check for contamination

Before trusting any tracking output, check per-camera detection-count
histograms (`{0,1,2,>2}` people per frame). If a camera regularly reports
**more than the real number of people**, something in the room (a
calibration mannequin, camera-operator equipment, a genuine bystander) is
getting picked up as a false person. This is not rare — one camera in this
dataset had 6 distinct background track IDs. Options, cheapest first:

1. Note the background track IDs during Phase 4's human review and just
   exclude them (no code change needed — they simply never get labeled).
2. An anatomical-plausibility filter on triangulated output (reject any
   frame whose shoulder-to-hip length falls outside ~0.25-0.70m) catches
   what slips through automatic association, but this is a safety net, not
   a primary defense.

## Phase 4: Human-verified identity (do this, not automatic association)

**This is the single highest-leverage step in the whole pipeline.**
Automatic cross-view association (reprojection-error minimization against a
per-frame reference camera) has a fundamental blind spot: during a full-
occlusion merge, it can silently reattach the wrong track ID to the wrong
person, and the mistake propagates to every camera's assignment for that
frame if the corrupted camera gets picked as reference. On this dataset,
4 hand-reviewed cameras beat *20* automatically-associated cameras on every
metric (coverage, torso-length accuracy, implausible-frame count — see
`README.md`'s results table). Camera count is not a substitute for correct
identity.

Process (full detail and a worked example in `IDENTITY_REVIEW_CHECKLIST.md`):

1. Open each camera's tracked video (from Phase 2). Watch it.
2. State, per camera, which raw track ID is which real person across which
   frame ranges, using consistent names (not the raw numeric IDs, which are
   unstable and get reused/reassigned across an occlusion). Call out
   background track IDs to discard (Phase 3) separately from real people.
3. **Where a stretch is genuinely too entangled to confidently call — say so
   and skip it.** Do not guess. With multiple cameras, another angle likely
   has a clean view of the same instant; a wrong guess is worse than a gap.
4. Record everything in `identity_map.json`: per camera, per person, a list
   of `{start, end, track_id}` frame ranges, plus `background_ids` and an
   `unclear` list with notes. Also record any `review_caveat` (e.g. "this
   camera's footage was hard to read, might have missed something") —
   cheap insurance for later debugging.
5. After each camera, spot-check with **`build_corrected_video.py <cam>
   <out.mp4>`** — re-draws that camera's tracked video using the identity
   map instead of raw track IDs (consistent per-person color, grey/dimmed
   for anything marked unclear). If it doesn't read right, fix the map
   before moving on, not after.

## Phase 5: Triangulate

**`triangulate_from_identity_map.py <calibration.json> <out_prefix>
cam01=keypoints_cam01.json cam05=... ...`** — reads `identity_map.json`
directly. Since a human already resolved every identity ambiguity, there's
no cross-view association left to compute: per frame, per person, gather
whichever cameras have a mapped detection and run linear DLT triangulation
(same fisheye-aware undistortion as the automatic version below). Includes
the same anatomical-plausibility safety net as Phase 3.

(`triangulate_multiperson.py` is the automatic-association predecessor —
kept for comparison/fallback if a full identity review isn't done yet, but
expect it to underperform per Phase 4.)

**Distortion model gotcha**: check whether the calibration gives 4
coefficients (`k1,k2,k3,k4` — OpenCV **fisheye** model, common for GoPro/wide
lenses) or 5 (`k1,k2,p1,p2,k3` — standard Brown-Conrady). Using
`cv2.undistortPoints` on fisheye data (or vice versa) silently misundistorts
every point before triangulation with no error thrown. `build_calibration.py`
tags each camera with `"distortion_model": "fisheye"` when applicable; the
triangulation scripts branch on that tag.

## Phase 6: Export and rig

1. **`export_freemocap_format.py <triangulated_personN.json>
   <recording_folder> <scale_to_mm>`** — converts to the folder/file layout
   `ajc27_freemocap_blender_addon` expects (COCO-17 joints → MediaPipe's
   33-point body layout, zero-filled hands/face, placeholder heel/toe
   offsets). Run once per person.

   **Coordinate-convention gotcha (cost a full diagnostic session to
   find)**: don't assume the calibration's world axes match Blender's Z-up
   convention. Check empirically: across many frames, compare
   `nose_axis - ankle_axis` for each candidate vertical axis — the real
   vertical one will be consistently one sign with a tight, plausible
   (~1-1.5m) magnitude; a wrong candidate will be noisy and inconsistent.
   Harmony4D's convention turned out to be Y-vertical, increasing
   *downward* — required remapping `(X,Y,Z) -> (X,Z,-Y)` before export (a
   proper 90° rotation, determinant +1 — verify whatever remap you use
   preserves handedness, or left/right will silently mirror). This step is
   dataset-specific; recheck it for any new calibration source, don't assume
   the Harmony4D remap applies elsewhere.

2. **`run_multiperson_addon.py <person0_folder> <person1_folder>
   <output.blend>`** — the addon's own top-level entry point clears the
   entire scene on every call, which would delete person 0 when loading
   person 1. This script bypasses that: calls `clear_scene()` once, then
   `MainController(...).load_data()` directly per person into the same
   `.blend`. Verified: the addon does correctly namespace both people's
   objects (no cross-person data corruption), Blender auto-suffixes
   colliding datablock names (`root_bone` → `root_bone.001`).

## Phase 7: Render and verify

- **`render_preview.py <blend> <frame> <out_prefix>`** — 3 static angles
  (front/side/three-quarter) at one frame. Fast sanity check.
- **`render_animation.py <blend> <frame_start> <frame_end> <cam_x> <cam_y>
  <cam_z> <out_png_prefix>`** — full animation as a PNG sequence (Blender's
  bundled build has no FFMPEG video output support — render stills, then
  `ffmpeg -framerate <fps> -i frame_%04d.png -c:v libx264 ...` separately).
- **Known open bug**: rendered figures may appear upside-down or collapsed
  to a tiny huddle. Confirmed root cause (this dataset): the addon's
  `put_skeleton_on_ground()` re-derives orientation internally from
  heel/toe/ankle cross products and can flip it regardless of the input
  data's own coordinate convention — fixing the *input* axis convention
  (Phase 6) does not fix this by itself. Not yet fixed; see
  `IDENTITY_REVIEW_CHECKLIST.md` for the full diagnostic writeup and next
  steps (need to actually read/patch the addon's own source).

## Diagnostic tools (use these before assuming a render bug is "real")

When a render looks wrong, don't guess from the final Blender output alone —
isolate which pipeline stage introduced the problem:

- **`render_raw_points.py <triangulated_personN.json> <frame> <out_prefix>`**
  — renders the raw triangulated joints as plain colored spheres, several
  camera angles, bypassing `export_freemocap_format.py` and the addon
  entirely. If this already looks wrong, the bug is upstream (triangulation
  or calibration). If it looks right, the bug is downstream (export or
  addon).
- **`build_raw_points_scene.py <person0.json> <person1.json>
  <output.blend>`** — same raw data, but as a full interactive, animated,
  scrubbable/orbitable `.blend` scene (skeleton bones between joints,
  colored by joint type). More reliable than picking static camera angles —
  a bad camera angle can make correctly-oriented data look wrong (this
  happened once; a numeric per-frame check across the whole clip resolved
  the ambiguity a single render couldn't).
- When opening any generated `.blend` for interactive inspection: it opens
  in "Solid" viewport shading by default, which **ignores material colors
  entirely** (looks grey regardless of what the script set). Either switch
  the viewport shading dropdown to "Material Preview" manually, or set
  `space.shading.type = "MATERIAL"` on every `VIEW_3D` space in
  `bpy.data.screens` before saving the file (iterate `bpy.data.screens`, not
  `bpy.context.window_manager.windows` — the latter is empty when the
  script runs with `--background`, since there are no live windows).

## Summary: what to actually run, in order

```
# Phase 1-2 (per camera)
ffprobe ...                                    # verify sync
export_keypoints.py <cam>.mp4 keypoints_<cam>.json
run_all_tracking.py 4                          # tracked videos for review

# Phase 3-4 (human, per camera, iterative)
open tracked_videos/<cam>_tracked.mp4
# ... record Bob/John ranges + background_ids into identity_map.json ...
build_corrected_video.py <cam> <cam>_corrected.mp4   # spot-check

# Phase 5-6
build_calibration.py <sequence> calibration.json <cam1> <cam2> ...
triangulate_from_identity_map.py calibration.json out cam1=keypoints_cam1.json ...
export_freemocap_format.py out_person0.json recording_person0 1000
export_freemocap_format.py out_person1.json recording_person1 1000
run_multiperson_addon.py recording_person0 recording_person1 output.blend

# Phase 7
render_preview.py output.blend <frame> preview
# if it looks wrong: render_raw_points.py / build_raw_points_scene.py first
```
