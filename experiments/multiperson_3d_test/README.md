# Can FreeMoCap's Blender addon hold multiple people? Tested with real data.

## Why this exists

Follow-up to `freemocap_addon_test/`: that proved the addon can rig one
tracked person. The open question was whether it could hold **two** people
in one scene — this uses real synchronized/calibrated multi-person footage
(not synthetic stand-ins) to test it end to end. Short answer: **the
mechanism works**, but the result has real, unfixed bugs — see "Known
issues" below. Not polished; parking here to pick up later once we're
designing the actual capture pipeline rather than chasing found footage.

## Source material

[CMU Panoptic Studio dataset](http://domedb.perception.cs.cmu.edu/), sequence
`160422_ultimatum1` (an "ultimatum game" negotiation — genuinely 2 people,
confirmed visually before downloading anything large). Public, no login,
via the toolbox's documented URL pattern
([panoptic-toolbox](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox)).
Free for non-commercial/research use.

- Picked 3 of the 31 HD cameras with good angular spread (pairwise 57-75°
  apart, computed from calibration camera positions — echoing FreeMoCap's own
  40-60° guidance from `IMPLEMENTATION_PLAN.md`'s Phase 1): `hd_00_13`,
  `hd_00_24`, `hd_00_25`.
- Full session videos are ~2.5GB *each*; downloaded only the **first 30
  seconds** of each via `ffmpeg -t 30` against the direct URL (server
  supports range requests, no need to pull the whole file).
- Calibration JSON: per-camera intrinsics (`K`, `distCoef`) and extrinsics
  (`R`, `t`) — genuine calibration, not something we derived ourselves.
- **Units are centimeters**, not FreeMoCap's usual millimeters — confirmed
  empirically (limb lengths were physically implausible at face value until
  scaled ×10). `export_freemocap_format.py` takes an explicit
  `input_unit_scale_to_mm` argument now instead of assuming.

## New problem: cross-view person association

Single-person triangulation (`freemocap_3d_test/`) didn't need this — with
one person, whatever a camera detects *is* the person. With two, each
camera's YOLO+ByteTrack track IDs are local to that camera; nothing says
"track 1 in camera 13" is the same physical person as "track 1 in camera 24."
`triangulate_multiperson.py` solves this per-frame via reprojection-error
minimization: pick a reference camera (whichever has exactly 2 confident
detections), seed/maintain global person 0/1 identity via 3D position
continuity frame-to-frame (not camera-local track IDs, which we already know
can silently switch — see `2d_tracking_test/README.md`'s Round 4b), then for
every other camera's detections, test both possible pairings against the
reference and keep whichever gives lower combined reprojection error.

**Bug found and fixed**: initial run corrupted ~9-30 frame bursts of one
person's data (limb lengths spiking to 2-3x normal). Root cause, confirmed
visually: an open door in the dome wall reveals a **real third person** (a
crew member in the control room) in camera 24's shot for part of the clip.
The association code had no way to say "matches neither tracked person" — it
always force-assigned every detection to whichever of the 2 people fit best,
even when that fit was bad (~610px apart in one case). Fixed with a
`MAX_REPROJECTION_ERROR` rejection threshold (100px) so a poor match gets
excluded rather than corrupting a real person's data.

Result: person 0 got 3D data for 601/902 frames (67%), person 1 for 576/902
(64%); 299 frames skipped entirely (no camera had 2 simultaneous confident
detections). Residual outlier clusters remain beyond the door-person fix —
not chased further tonight.

## The actual question: does the addon support multiple people?

`ajc27_freemocap_blender_addon`'s own top-level entrypoint
(`ajc27_run_as_main_function` in `main.py`) calls `clear_scene()` — "Scorch
the earth \o/", deletes every object, purges orphans — before every load.
Calling it twice the normal way would delete the first person before adding
the second.

`run_multiperson_addon.py` bypasses this: calls `clear_scene()` once, then
`MainController(...).load_data()` **directly** (the same call the entrypoint
makes internally) once per person, into the same `.blend` file, without
clearing between them.

**Result: it works.** Checked directly in the saved file:
```
Armature objects: ['recording_person0_rig', 'recording_person1_rig']
Armature datablocks: ['root_bone', 'root_bone.001']
Mesh objects: 130 total, correctly .001-suffixed for person 1
```
One thing flagged as a risk beforehand (an armature *datablock*, as opposed
to the object wrapping it, appeared hardcoded to `"root_bone"` rather than
namespaced by recording name) turned out fine in practice — Blender's own
name-collision handling auto-suffixed the second one (`root_bone.001`)
rather than colliding. No data corruption, no overwriting.

## Known issues (not fixed — picking this up later)

1. **Both people end up standing on top of each other.** Each person's own
   `put_data_in_inertial_reference_frame()` step re-centers *that person* to
   world origin independently (confirmed: both rigs' origin empties sit at
   exactly `(0,0,0)`) — so the combined scene loses their true relative
   positions from the actual capture (they were ~1.5-2m apart, facing each
   other). Fixing this needs computing the real relative offset from the
   pre-grounding coordinate frame and re-applying it through person 0's
   grounding rotation — didn't do this yet.
2. **One rig renders upside-down / inverted on Z.** Not root-caused. Prime
   suspect: `put_skeleton_on_ground()`'s orientation derivation (cross
   products of heel/foot_index/head-center points — see
   `freemocap_addon_test/README.md`'s notes on that function) may be getting
   a degenerate or flipped basis from our **heel/foot_index placeholders**,
   which are offset from the ankle along a *fixed world axis* regardless of
   which way that specific person is actually facing (see
   `export_freemocap_format.py`'s `HEEL_OFFSET_MM`/`TOE_OFFSET_MM`) — fine
   for the single-person case where we only had one orientation to get right,
   not fine here where two different people face different directions.
3. **The other rig has anatomically implausible leg bending.** Same likely
   root cause as #2 — fixed-axis heel/toe placeholders don't correspond to
   real foot geometry, and the rig's knee/ankle constraints are working from
   that bad geometry.

**Likely real fix for #2/#3**: derive heel/foot_index placeholder direction
from each person's actual facing direction (e.g. the hip-to-shoulder or
movement-direction vector) instead of a fixed world axis — didn't implement
tonight.

## What this does and doesn't prove

**Does prove**: the addon's multi-person mechanism itself is sound (proper
namespacing, no cross-person data corruption) once you bypass its
single-person-oriented entrypoint. Cross-view person association from real
multi-camera footage is solvable with a straightforward reprojection-error
method, though it needs a rejection threshold to handle real-world
footage containing more people than the ones you're tracking.

**Doesn't prove**: that this is production-ready. Three real bugs (above)
are open. This was found footage (CMU Panoptic, not our own capture), so it
also doesn't say anything new about judo specifically — the point tonight
was purely "can the addon do multi-person at all," which is now answered.

**Next step** (explicitly deferred, not tonight): stop iterating on found
footage and start designing the actual capture pipeline per
`IMPLEMENTATION_PLAN.md` — real cameras, real calibration, informed by
everything learned across all four `experiments/` subfolders this session.

## Reproducing

```
cd experiments/multiperson_3d_test
# download 30s from 3 cameras + calibration (see script comments for exact URLs)
# ... export_keypoints.py per camera (from 2d_tracking_test/) ...
python3 triangulate_multiperson.py calibration_160422_ultimatum1.json triangulated \
    cam13=keypoints_cam13.json cam24=keypoints_cam24.json cam25=keypoints_cam25.json

python3 export_freemocap_format.py triangulated_person0.json recording_person0 10
python3 export_freemocap_format.py triangulated_person1.json recording_person1 10

/Applications/Blender.app/Contents/MacOS/Blender --background --python run_multiperson_addon.py -- \
    "$(pwd)/recording_person0" "$(pwd)/recording_person1" "$(pwd)/multiperson_output.blend"
```

Downloaded videos, keypoint/triangulation JSON, model weights, recording
folders, and `.blend` files are not committed (see `.gitignore`) — only the
scripts and this write-up.
