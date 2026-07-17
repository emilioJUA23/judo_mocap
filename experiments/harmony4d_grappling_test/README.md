# Real grappling footage through the full pipeline: fisheye calibration → triangulation → Blender rig

## Why this exists

Follow-up to `multiperson_3d_test/` (CMU Panoptic "ultimatum1" — 2 people
talking, no physical contact). That proved the cross-view association +
Blender multi-person mechanism works, but never stress-tested real
occlusion from genuine grappling. This test uses **Harmony4D**
(`Voxel51/Harmony4D` on Hugging Face, arXiv 2410.20294), a real hardware-
synced 20+-camera GoPro rig recording of two people wrestling/grappling —
the closest public substitute for judo contact, since no judo-specific
multi-camera dataset exists.

## Source material

Sequence `040_grappling2` (internal Harmony4D file suffix `-14`): 25.9s,
20fps, 3840x2160, standing grip fighting into a full takedown-to-ground
transition. Picked over 15 other grappling sequences and several `mma`
sequences for being the longest with a genuine standing→ground transition
(the hardest occlusion case, closest to a judo throw).

- Pulled sample-level metadata (`activity`, `sequence_name`, per-camera
  intrinsics/extrinsics) directly from the dataset's `samples.json` via the
  Hugging Face API — **did not need to install FiftyOne or mongo**, just
  parsed the raw sample documents. Saved as `harmony4d_samples.json` here.
- 4 of the 20 exo cameras, picked for angular spread: computed each
  camera's world position from its extrinsics (`C = -Rᵀt`), found they sit
  in a ring ~3.5m radius, then picked `cam01`/`cam10`/`cam14`/`cam20` at
  roughly 90° apart (full-ring spread — more than the 40-60° adjacent-camera
  guidance in `IMPLEMENTATION_PLAN.md`, which is for a partial arc, not a
  360° ring).
- Confirmed genuinely hardware-synced: all 4 downloaded files are exactly
  518 frames / 25.900s / 20fps.

**Correction to an earlier claim** (carried from before this session, sourced
from the dataset docs): Harmony4D is **not** 60fps — `ffprobe` against the
actual served files shows 20fps. Matters here because this project's own
plan targets 60fps+ specifically to avoid motion blur on fast throws; this
test data will show more blur/skip on fast transitions than a real capture
rig should.

## New problem: fisheye distortion model mismatch

CMU Panoptic (used in `multiperson_3d_test/`) provides the standard 5-
parameter Brown-Conrady distortion model. Harmony4D's `camera_intrinsics`
gives exactly 4 coefficients (`k1,k2,k3,k4`) — that's OpenCV's **fisheye**
model signature (GoPro wide lenses are genuinely fisheye), not the standard
one. Reusing the CMU script's `cv2.undistortPoints` unmodified would have
silently misundistorted every 2D point before triangulation. Fixed in this
folder's `triangulate_multiperson.py` by tagging each camera with
`"distortion_model": "fisheye"` in `build_calibration.py`'s output and
branching to `cv2.fisheye.undistortPoints` per-camera.

## New problem: false-positive person detections from room equipment

Triangulation initially produced physically impossible torso lengths (mean
~0.6-1.0m, max up to **116m** — a real human is ~0.4-0.55m shoulder-to-hip).
Root cause, confirmed by checking per-camera detection counts: `cam10`/
`cam14`/`cam20` detect 3-6 "people" per frame instead of 2 — the capture
room has a calibration mannequin and camera-operator equipment visible
along the wall (visible in the contact-sheet previews) that YOLO
occasionally false-positives as a person. `cam01`'s angle doesn't see them
and stayed clean (always exactly 2 detections). The existing
`MAX_REPROJECTION_ERROR` rejection threshold didn't catch every bad
pairing — a false positive can still look geometrically consistent with a
real person from two viewpoints.

Same class of bug as `multiperson_3d_test/README.md`'s "crew member through
an open door" case; same fix philosophy, different specific check: added an
anatomical plausibility filter (reject any frame whose triangulated
shoulder-to-hip length falls outside 0.25-0.70m) in `triangulate_multiperson.py`,
treating rejected frames as missing data (interpolated over downstream,
same as any other gap). After the fix: torso length mean 0.51-0.55m,
std ~0.06m, range 0.28-0.70m — anatomically sane.

## Result

- Person 0: 419/518 frames with 3D data (81%), 47 frames rejected as
  implausible.
- Person 1: 455/518 frames with 3D data (88%), 1 frame rejected.
- 50/518 frames skipped entirely (no camera had 2 simultaneous confident
  detections).

This is **better coverage than the CMU Panoptic test** (which got 64-67%)
despite this being genuinely harder footage (real contact, not just
proximity) — likely because 4 cameras instead of 3, plus the anatomical
filter catching bad frames that would otherwise have looked "valid."

Ran both people through `export_freemocap_format.py` →
`run_multiperson_addon.py` exactly as in `multiperson_3d_test/`. The
multi-person mechanism itself worked again (no cross-person data
corruption, proper `.001` namespacing). Rendered preview frames at frame
250 (standing grip-fighting) and frame 400 (near the ground transition):
`preview_frame250_*.png`, `preview_frame400_*.png`.

**One person renders correctly** — anatomically plausible, dynamically
posed (leaning, reaching, crouching — visibly tracking the real grappling
motion). **The other renders broken**: its bone-mesh Z-coordinates are all
negative (below the ground plane), consistent with `multiperson_3d_test/README.md`'s
already-documented, not-yet-fixed bug #2 (rig inverted on Z, traced to the
`HEEL_OFFSET_MM`/`TOE_OFFSET_MM` placeholders using a fixed world axis
instead of that person's actual facing direction) — now confirmed to
reproduce on a second, independent dataset. Not a new bug; still not fixed
here either.

## Follow-up: does using all 20 cameras help?

Downloaded the remaining 16 exo cameras (all 20 total for this sequence),
built a 20-camera calibration/keypoint set, and re-ran triangulation +
rigging exactly as above, to see whether more angles measurably improves
things or whether 4 was already enough.

- Person 0: 498/518 (96%, up from 81%), only 5 frames rejected as
  implausible (down from 47).
- Person 1: 461/518 (89%, about flat vs. 88%), 53 frames rejected as
  implausible (up from 1) — more cameras also means more chances to pair
  a real detection against the room's false-positive mannequin/equipment
  detections, so the anatomical filter had more work to do here.
- **Frames skipped entirely dropped to 0** (from 50/518) — with 20 views
  there's essentially always some pair that has 2 simultaneous confident
  detections, even during the heaviest occlusion around the takedown.
- Torso-length accuracy stayed tight in both runs (mean ~0.53-0.54m, std
  ~0.06m) — quality didn't degrade by adding more (noisier, more false-
  positive-prone) camera views.

**The Z-inversion rig bug is unaffected by camera count** — identical in
both the 4-camera and 20-camera Blender renders. Confirms it's purely a
`export_freemocap_format.py` heel/toe-placeholder issue, not a triangulation
data-quality problem that better camera coverage could paper over.

**Bottom line**: more cameras helps the triangulation genuinely (fewer
frames dropped entirely, better coverage for the harder-to-track person),
at the cost of more false-positive contamination to filter out. Doesn't
touch the rigging bug at all — that fix has to happen in the Blender
export step, not the capture/triangulation step.

## Follow-up: human-verified identity beats every automatic approach

Automatic cross-view association has a real blind spot: during a full-
occlusion merge, it can silently reattach the wrong track ID to the wrong
physical person, and if that camera gets picked as the frame's reference,
the mistake propagates to every other camera's assignment that frame.
Confirmed happening for real in `cam01` around frames 383-408.

Instead of tuning the automatic algorithm further, did a full human-verified
identity review: watched each camera's tracked video (frame counter burned
in), called out which raw track ID is which real person across which frame
ranges using consistent names ("Bob"/"John") instead of unstable numeric
IDs, explicitly skipping anything genuinely too entangled to call rather
than guessing. Full process, per-camera log, and the resulting
`identity_map.json` are in `IDENTITY_REVIEW_CHECKLIST.md`. Built
`triangulate_from_identity_map.py` to consume that map directly — no
cross-view association algorithm needed once a human has already resolved
every ambiguity.

Result on a 4-camera trial (cam01/cam05/cam07/cam16, picked for angular
spread + per-camera reliability score):

| Approach | Cameras | Bob coverage | John coverage | Torso std | Implausible frames |
|---|---|---|---|---|---|
| Automatic | 4 | 81% | 88% | 0.059 / 0.064 | 47 / 1 |
| Automatic, unfiltered | 20 | 96% | 89% | 0.059 / 0.064 | 5 / 53 |
| Automatic, reliability-filtered | 20 | 67% | 72% | 0.045 / 0.039 | 40 / 1 |
| **Human-verified identity** | **4** | **99.8%** | **99.0%** | **0.030 / 0.049** | **0 / 0** |

4 hand-reviewed cameras beat every automatic approach tried, including both
20-camera ones — best coverage, tightest torso accuracy, zero implausible
frames. Confirms identity was the actual bottleneck all along, not camera
count.

## Z-inversion bug: root-caused, partially fixed

Used the human-verified 4-camera data (cleanest available) to finally
isolate the long-standing "one person renders upside-down" bug, by
rendering the RAW triangulated joints directly — before
`export_freemocap_format.py` or the addon touch anything — as an animated
point cloud (`build_raw_points_scene.py` → `raw_points_scene.blend`,
scrubbable/orbitable in Blender itself, not just static angles).

Confirmed numerically (497 frames) and visually: **Y is the true vertical
axis** in Harmony4D's calibration convention, and it increases *downward*
(`nose_Y - ankle_Y` negative in 100% of frames, mean -1.27m). X-Z is the
ground plane. Neither the calibration nor our triangulation was wrong — the
axis convention was just never corrected for Blender's Z-up expectation.

Fixed in this folder's `export_freemocap_format.py`: remap
`(X,Y,Z) -> (X,Z,-Y)`, a proper 90° rotation (determinant +1, no mirroring).
Verified the fix lands correctly in the exported `.npy` data. **But the
final Blender render was unchanged** — meaning the addon internally
re-derives its own orientation (`put_skeleton_on_ground()`, from heel/toe/
ankle cross products) regardless of the input's coordinate convention, and
silently re-flips it. This is the same bug class flagged in
`multiperson_3d_test/README.md`'s original CMU Panoptic test, now precisely
localized to a specific addon function rather than a vague note — but not
yet fixed, since that requires reading the addon's own source, not just
probing from outside. Full diagnostic writeup and next steps in
`IDENTITY_REVIEW_CHECKLIST.md`.

## What this does and doesn't prove

**Does prove**: the full pipeline (fisheye-calibrated multi-camera
triangulation → cross-view person association → anatomical outlier
rejection → FreeMoCap Blender rig) runs end-to-end on **real, physically-
contacting grappling footage**, and with human-verified identity, 3D data
quality is essentially solved — 99%+ coverage, zero anatomically implausible
frames, on just 4 cameras. Every data-side problem found here (fisheye
distortion, false-positive detections, cross-view identity, coordinate
convention) turned out fixable with a targeted, explainable check.

**Doesn't prove**: that the Blender visualization is presentation-ready —
the rig still renders upside-down, now root-caused to the addon's own
internal `put_skeleton_on_ground()` re-deriving orientation regardless of
input data (see above), rather than anything about data quality or camera
count. This is the same open issue flagged (and deferred) in
`multiperson_3d_test/README.md`, now much more precisely localized but
still not fixed.

## Reproducing

```
cd experiments/harmony4d_grappling_test
python3 build_calibration.py 040_grappling2 calibration_040_grappling2.json cam01 cam10 cam14 cam20
.venv/bin/python3 export_keypoints.py cam01_040grappling.mp4 keypoints_cam01.json   # x4 cameras
.venv/bin/python3 triangulate_multiperson.py calibration_040_grappling2.json triangulated \
    cam01=keypoints_cam01.json cam10=keypoints_cam10.json cam14=keypoints_cam14.json cam20=keypoints_cam20.json
.venv/bin/python3 export_freemocap_format.py triangulated_person0.json recording_person0 1000
.venv/bin/python3 export_freemocap_format.py triangulated_person1.json recording_person1 1000
/Applications/Blender.app/Contents/MacOS/Blender --background --python run_multiperson_addon.py -- \
    "$(pwd)/recording_person0" "$(pwd)/recording_person1" "$(pwd)/multiperson_output.blend"
```

Downloaded videos, keypoint/triangulation JSON, model weights, recording
folders, and `.blend` files are not committed (see repo `.gitignore`
pattern from `multiperson_3d_test/`) — only the scripts, calibration
builder, and this write-up.
