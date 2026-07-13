# Phase 0 spike: 2D multi-person tracking on found footage

## What this tests

The core Phase 0 risk question (see `IMPLEMENTATION_PLAN.md`): can MediaPipe-family
pose tracking distinguish and track two judoka separately through grip fighting and
a throw? Tested here on a single monocular video (no physical camera setup needed)
using MediaPipe Tasks `PoseLandmarker` in multi-pose mode (`num_poses=2`) — this is
the same BlazePose model family FreeMoCap's `skellytracker` is built on, run in its
multi-person-capable configuration (i.e. this doubles as an early look at fallback
option 1, "swap the 2D tracker," from `IMPLEMENTATION_PLAN.md`).

## Source material

- Video: IJF Academy / Kodokan instructional clip, "Ippon-seoi-nage"
  (`https://www.youtube.com/watch?v=FQnOlCxo4oI`), downloaded via `yt-dlp`,
  1920x1080 @ 25fps.
- Two 3-second clips extracted with `ffmpeg`:
  - `clip_lateral_04_07.mp4` (0:04–0:07) — side-on camera angle, full entry + throw.
  - `clip_frontal_40_43.mp4` (0:40–0:43) — front-on camera angle, same technique
    demonstrated again for the frontal-angle teaching shot.
  - Note: these are two **separate repetitions** shot from **fixed, uncalibrated
    broadcast cameras**, not synchronized simultaneous multi-camera footage of one
    instant — relevant to the 3D discussion below.

## Method

`track_2person.py` runs MediaPipe `PoseLandmarker` (`pose_landmarker_full.task`,
`num_poses=2`) frame-by-frame over each clip, draws both detected skeletons with
distinct colors/IDs, and tallies how many people were detected per frame.

## Results

| Clip | Frames | 0 people | 1 person | 2 people | >2 (false pos.) |
|---|---|---|---|---|---|
| lateral (4-7s) | 75 | 6 | 61 | 8 | 0 |
| frontal (40-43s) | 75 | 1 | 74 | 0 | 0 |

**Two people were correctly separated in only 8/150 frames total (~5%).**

Visual inspection of sample frames (see annotated output videos, not committed —
see below) shows two distinct failure modes, both bad:

1. **Silent drop**: one person (often uke, especially once thrown to the ground)
   gets no skeleton at all, even standing clearly apart from the other person.
   MediaPipe's pose models are trained mostly on upright single-subject poses and
   struggle with a person lying on the mat.
2. **Chimera skeleton**: when the two people's silhouettes overlap in the frame
   (most of the frontal-angle clip), the detector fuses body parts from both
   people into a single reported skeleton — e.g. one arm from person A, legs split
   between A and B. This is worse than a missed detection: it produces
   plausible-looking but physically meaningless keypoints, which would silently
   corrupt any downstream 3D triangulation rather than just leaving a gap.

The frontal angle (where the two bodies' silhouettes overlap more from the
camera's point of view) was uniformly worse than the lateral angle — 0% two-person
frames vs. ~11%.

## Interpretation

This confirms the Phase 0 risk was justified: the current tracker configuration is
not usable for two-person judo capture as-is, even in the relatively "easy" case of
standing grip fighting/entries (not full newaza). Per `IMPLEMENTATION_PLAN.md`'s
fallback list, this pushes toward fallback options 2-4 (scope down to
non-overlapping moments only, wearable IMU suits, or commercial multi-person mocap)
rather than option 1 (swap tracker) alone — since the tracker tested here *is*
already the multi-person-capable option, and it still failed badly on real contact.
It's possible a different/heavier multi-person model, tighter cropping per person,
or a two-camera setup (different angles reduce silhouette overlap, per the
lateral-vs-frontal gap seen here) still salvages option 1; that's the next thing
worth testing before ruling it out entirely.

## On attempting 3D from this footage

Not attempted, and not valid to attempt with this material: FreeMoCap's 3D
triangulation (`aniposelib`) requires (a) calibration data (intrinsics/extrinsics)
for each camera, which we don't have for these broadcast cameras, and (b)
frame-synchronized simultaneous footage of the same instant from multiple angles.
The lateral and frontal clips here are two **different repetitions** of the throw,
not two angles of the same instant, so even setting calibration aside, "triangulating
between them" would be combining mismatched timing/poses and produce meaningless
output. Real 3D testing needs our own physically synchronized, calibrated cameras
(back to the plan's Phase 0 physical spike) — this experiment only tested the 2D
tracking layer, which was the cheap thing to rule out first, and it's the part that
already failed.

## Reproducing

```
cd experiments/2d_tracking_test
python3.13 -m venv .venv && .venv/bin/pip install mediapipe opencv-python
# download pose_landmarker_full.task (see track_2person.py header for URL)
.venv/bin/python track_2person.py <clip.mp4> <output_annotated.mp4>
```

Video files, extracted frames, the downloaded model, and the venv are not committed
(see `.gitignore`) — only the script and this write-up.
