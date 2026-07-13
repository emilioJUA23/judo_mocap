# Real 3D triangulation test (vs. the judo experiments' flat 2D hack)

## Why this exists

Every judo clip in `experiments/2d_tracking_test/` used found YouTube footage:
uncalibrated cameras, and (for the multi-angle clips) different repetitions rather
than truly synchronized simultaneous views. That's fine for testing 2D tracking
robustness, but it meant we could never do real 3D triangulation — only a
depth-less "flatten 2D keypoints onto a plane" visualization in Blender, which is
genuinely hard to read (see `2d_tracking_test/README.md`'s Blender section).

This experiment uses **FreeMoCap's own official sample dataset** — actually
synchronized, actually calibrated — to show what real 3D triangulation looks like,
and to confirm the same 2D tracker (YOLO11-pose) we validated on judo footage can
feed a real multi-view triangulation pipeline.

## Source data

[FreeMoCap Sample Data](https://figshare.com/articles/media/Freemocap_Sample_Data/23582268)
(figshare, DOI 10.6084/m9.figshare.23582268.v7, GPL 3.0+, public/no login,
~159MB): 3 synchronized cameras (`Cam1`/`Cam2`/`Cam3`, 720x1280 portrait, 30fps,
1108 frames each, ~37s) of one person doing a dynamic movement routine in a room,
plus `freemocap_sample_data_camera_calibration.toml` — real camera intrinsics
(focal length, distortion) and extrinsics (rotation, translation) from an actual
Charuco-board calibration, the same kind our own captures would need to produce.

Downloaded directly (`https://ndownloader.figshare.com/files/53681960`, found via
the Figshare API — the article page itself 403s to automated fetches, and SimTK's
OpenCap dataset, the other candidate, turned out to require an account despite
initial research suggesting otherwise).

## Method

1. `export_keypoints.py` (same script used for the judo clips) runs YOLO11x-pose
   independently on each of the 3 camera videos → 3 separate 2D keypoint JSONs.
   Single person in frame, so no identity/occlusion complications to worry about
   here (unlike the judo footage).
2. `triangulate.py` — new for this experiment. Parses the calibration TOML (camera
   matrix, distortion, rotation, translation per camera), builds a projection
   matrix per camera, undistorts each 2D point, and triangulates real 3D XYZ per
   joint per frame via linear DLT (SVD), using every camera with a confident
   detection that frame (2 or 3 views). 1077/1108 frames (97%) got at least some
   3D data.
3. **Sanity check before trusting the output:** computed limb lengths (shoulder
   width, upper arm, thigh) across all frames. Physically plausible values (~43cm
   shoulder width, ~51cm thigh) with ~5-6% frame-to-frame jitter — consistent with
   real triangulation noise, not garbage.
4. **Axis orientation wasn't free:** the calibration's world frame is centered on
   camera 1, not any "up is Z" convention. Checked which axis actually separates
   head from feet (`nose` vs. `left_ankle` position, averaged across frames) —
   turned out to be the raw Y axis, and inverted (nose ends up *numerically lower*
   in raw Y than the ankle, i.e. Y increases downward in this camera-centric
   frame). `build_blender_scene_3d.py` remaps raw `(x, y, z)` → Blender
   `(x, z, -y)` so "up" actually lands on Blender's Z-up convention.
5. Rendered 3 preview angles headlessly (`render_preview.py`) before opening
   interactively, specifically to catch an axis mistake before declaring success
   rather than after. All 3 show a recognizable, anatomically plausible upright
   human figure with real depth (visibly different arm/torso positions between the
   front and 3/4 views — the kind of thing a flat 2D projection can't produce).

## Result

Genuine 3D animation: `freemocap_sample_3d_skeleton.blend` — orbit the viewport
freely (unlike the judo Blender scenes, which only look correct from the original
camera angle since they're flattened onto one plane). 1108-frame timeline at 30fps
matching the source video.

## Reproducing

```
cd experiments/freemocap_3d_test
python3.13 -m venv .venv && .venv/bin/pip install ultralytics opencv-python-headless numpy
curl -L -o freemocap_sample_data.zip https://ndownloader.figshare.com/files/53681960
unzip freemocap_sample_data.zip -d extracted

VIDEO_DIR=extracted/freemocap_sample_data/synchronized_videos
for cam in Cam1 Cam2 Cam3; do
  .venv/bin/python export_keypoints.py \
    "$VIDEO_DIR/sesh_2022-09-19_16_16_50_in_class_jsm_synced_${cam}.mp4" "keypoints_${cam}.json"
done

.venv/bin/python triangulate.py \
  extracted/freemocap_sample_data/freemocap_sample_data_camera_calibration.toml \
  triangulated_3d.json \
  Cam1=keypoints_Cam1.json Cam2=keypoints_Cam2.json Cam3=keypoints_Cam3.json

/Applications/Blender.app/Contents/MacOS/Blender --background --python build_blender_scene_3d.py \
    -- triangulated_3d.json freemocap_sample_3d_skeleton.blend
open -a Blender freemocap_3d_test/freemocap_sample_3d_skeleton.blend
```

Downloaded data, generated JSON/videos, the venv, and the model weights are not
committed (see `.gitignore`) — only the scripts and this write-up.

## What this does and doesn't prove for the judo POC

**Does prove:** the same tracker validated on judo footage can feed a real
triangulation pipeline given actual synchronized/calibrated cameras, and the
mechanics of getting from 2D keypoints → real 3D → Blender all work end to end.

**Doesn't prove:** anything new about the two-person occlusion problem — this
dataset is single-person by design, so it sidesteps exactly the hard part judo
introduces. The judo-specific risk findings in `../2d_tracking_test/README.md`
still stand; this experiment is purely about the 3D mechanics being sound once we
have real calibrated cameras (Phase 0/1 in `IMPLEMENTATION_PLAN.md`).
