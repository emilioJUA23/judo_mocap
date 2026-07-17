# Human identity review: 20-camera 040_grappling2

## Why this exists

Automatic cross-view person association (`triangulate_multiperson.py`) picks
global identity per frame via reprojection-error minimization against a
reference camera. That works, but it has a real blind spot: during a
full-occlusion merge (two bodies overlapping so much the detector briefly
treats them as one, then re-splits), the algorithm can silently reattach the
wrong track ID to the wrong physical person — and if the corrupted camera
happens to get picked as that frame's reference, the mistake propagates to
every other camera's assignment for that frame too. We confirmed this
happens for real in `cam01` around frames ~383-408 (the takedown/level-change),
and the automatic `MAX_REPROJECTION_ERROR` + anatomical-plausibility filters
don't always catch it (a wrong-but-geometrically-plausible pairing can slip
through both).

With 20 synchronized camera angles of the same moment, we don't need the
algorithm to guess through an occlusion that confuses it — a **different**
camera very likely has a clean, unambiguous view of the same instant. This
review replaces automatic guessing with direct human ground truth, camera by
camera, then lets the pipeline fall back to whichever cameras were actually
clear at each moment.

## What we're doing

For each of the 20 tracked videos in `tracked_videos/` (frame number burned
in at bottom, per-camera YOLO+ByteTrack track IDs drawn per person):

1. Watch the video.
2. Call out, in plain language, which raw track ID is which real person
   across which frame ranges — using consistent human names for the two
   subjects (**Bob** and **John**) instead of the raw, unstable numeric IDs,
   e.g.: *"id1 is Bob from frame 0 to 317, id9 is Bob from frame 319 to 517,
   id8 is John from frame 103 to 324."*
3. Where a stretch is too entangled to confidently tell Bob from John (a
   real full-occlusion merge, not just close contact) — **say so explicitly
   and we skip it** for that camera, rather than force a guess. Those frames
   get excluded from that camera's contribution to triangulation; one of the
   other 19 angles fills the gap if it had a clearer view of that instant.
4. Move to the next camera.

## What happens with this afterward

Once all 20 cameras are annotated, the frame-range statements above become a
per-camera, per-frame `{track_id -> Bob | John | unclear}` map — direct
human-verified ground truth, replacing the automatic reprojection-error
guessing entirely (not just supplementing it). That map feeds back into
`triangulate_multiperson.py` in place of its current global-assignment step,
then we re-triangulate and re-render the Blender rig from clean identities,
and compare against the automatic (unfiltered and reliability-filtered)
20-camera runs already on record in `README.md`.

## Status: cam01 validated as a success

The `cam01_before_after.mp4` side-by-side (raw flickering IDs vs. corrected
Bob/John labels with unclear stretches dimmed) confirmed the approach works
end to end: consistent identity across the id1/id9 swap, entanglement
correctly excluded, everything else left alone. Confirmed by direct human
review of the comparison video.

**Next step, scoped down from "all 20" to a first real trial**: pick 3 more
cameras (4 total) with good angular spread across the ring, repeat this same
review process on each, then re-triangulate and re-render using this
human-verified 4-camera identity map — a first end-to-end test of whether
manually-corrected identity (vs. automatic reprojection-error guessing)
produces a visibly better render. Full 20-camera review remains the eventual
goal; this 4-camera trial is the checkpoint before investing in the rest.

Picked by balancing angular spread (computed from camera extrinsics) against
per-camera reliability score (`reliability_mask.json`, the ±5-frame-window
stability heuristic from the earlier automatic-filtering experiment — a
decent proxy for "how messy is this camera's raw tracking," useful for
picking cameras that'll be pleasant to hand-review too):

| Camera | Azimuth | Reliability | Status |
|---|---|---|---|
| cam01 | 93.7° | 70.7% | done |
| cam05 | 193.5° | 33.6% | done |
| cam07 | 225.4° | 53.9% | done |
| cam16 | 330.4° | 27.8% | done |

## Checklist

- [x] cam01 — done, see log below
- [ ] cam02
- [ ] cam03
- [ ] cam04
- [x] cam05 — done, see log below
- [ ] cam06
- [x] cam07 — done, see log below
- [ ] cam08
- [ ] cam09
- [ ] cam10
- [ ] cam11
- [ ] cam12
- [ ] cam13
- [ ] cam14
- [ ] cam15
- [x] cam16 — done, see log below
- [ ] cam17
- [ ] cam18
- [ ] cam19
- [ ] cam20

## Notes / running log

### cam01

- Bob: `id1` frames 0-384, `id9` frames 398-517
- John: unclear 0-61, `id2` 61-93, unclear 93-103, `id8` 103-322, unclear
  322-336, `id9` 336-384, `id1` 398-517
- Entanglement (skip both): 384-398 (the level-change/takedown)
- Notable: `id1` and `id9` **fully swap meaning** across the entanglement —
  `id1` is Bob before it and John after; `id9` is John before it and Bob
  after. A naive "same track ID = same person for the whole clip" approach
  would have been wrong for the entire second half of this camera.

### cam05

- Bob: `id2` frames 1-127, `id9` frames 132-517
- John: `id1` frames 1-195, `id11` 212-251, `id13` 285-438, `id18` 454-517
- Background (discarded): `id3`, `id4`, `id12`
- Excluded: `id17` at frame 404 (entanglement artifact, not a real 3rd
  person), frame 517 (both fuse into one detection at the very end)
- Confirmed via `cam05_corrected.mp4` — reviewer called it a clean result.

### cam07

- Bob: `id3` frames 1-517 (no swapping the whole clip)
- John: `id1` frames 1-180, `id8` frames 187-517
- Background (discarded): `id2`, `id7`, `id13`
- Caveat: reviewer flagged this camera's footage as harder to read clearly;
  no entanglement spotted but a missed occlusion event can't be fully ruled
  out. Worth a second pass if this camera's contribution looks off later.
- Confirmed via `cam07_corrected.mp4`.

### cam16

- Bob: `id1` frames 0-215, `id13` frames 253-477, `id32` frames 484-517
- John: `id2` frames 0-131, `id10` frames 140-364, `id24`/`id27` flicker
  383-517 (id24 383-386, id27 386-402, id24 402-517)
- Background (discarded): `id3`, `id9`, `id15`, `id22`, `id23`, `id29` — by
  far the most background contamination of the 4 cameras in this trial
- Excluded: 364-383 (entanglement — id10/id24 overlap and flicker)
- Resolved a real ambiguity during review: id13 (253-477) overlaps with
  id10/id24 (John's track), so it couldn't also be John — confirmed as Bob
  picking up after id1 ends at 215.
- Confirmed via `cam16_corrected.mp4`.

## 4-camera trial: result

Built `triangulate_from_identity_map.py` — reads `identity_map.json`
directly instead of guessing cross-view identity via reprojection error.
Since a human already resolved every ambiguous moment, there's no
association algorithm left to run: for each frame, just gather whichever
cameras have a mapped Bob/John detection and triangulate.

| Approach | Cameras | Bob coverage | John coverage | Torso std (Bob/John) | Implausible frames |
|---|---|---|---|---|---|
| Automatic | 4 | 81% | 88% | 0.059 / 0.064 | 47 / 1 |
| Automatic, unfiltered | 20 | 96% | 89% | 0.059 / 0.064 | 5 / 53 |
| Automatic, reliability-filtered | 20 | 67% | 72% | 0.045 / 0.039 | 40 / 1 |
| **Human-verified identity** | **4** | **99.8%** | **99.0%** | **0.030 / 0.049** | **0 / 0** |

**4 human-reviewed cameras beat all three automatic approaches, including
the 20-camera ones** — best coverage, tightest torso-length accuracy, zero
implausible frames. Direct confirmation that identity was the actual
bottleneck, not camera count.

**Rig render**: same known Z-inversion bug as every prior test (see
`multiperson_3d_test/README.md` and this experiment's main `README.md`) —
but notably, this time **both** people render upside-down rather than just
one. Since the underlying 3D data here is by far the cleanest we've
produced, this confirms the bug lives entirely in the Blender export step
(`export_freemocap_format.py`'s heel/toe placeholder direction), totally
independent of data/identity quality. Better data doesn't fix it, and
doesn't make it worse either — orthogonal problem.

**Decision made same day**: went after the rigging bug rather than deferring
it, since data quality was no longer in question. See below.

## Z-inversion bug: root-caused, partially fixed, one real bug remains

Built two diagnostic tools to isolate exactly where the inversion enters the
pipeline, bypassing the addon entirely:

- `render_raw_points.py` — renders the RAW triangulated joints (straight out
  of `triangulate_from_identity_map.py`, before `export_freemocap_format.py`
  or the addon touch anything) as plain colored spheres from a few fixed
  camera angles.
- `build_raw_points_scene.py` — same raw data, but as a full interactive
  `.blend` scene (`raw_points_scene.blend`): both people, all 518 frames,
  animated joint spheres (colored by joint type: white=head, orange=
  shoulders, yellow=elbows/wrists, green=hips, blue=knees, red=ankles) with
  skeleton bones between them (colored by person). Lets a human scrub and
  orbit the raw geometry directly instead of guessing from static angles —
  which mattered, because the first static-angle attempt gave a misleading
  read (see below).

**Finding #1 (numeric, decisive)**: compared `nose_Y - ankle_Y` vs.
`nose_Z - ankle_Z` across 497 frames of raw triangulated data. The Y
comparison was negative in **100%** of frames (mean -1.27m, std 0.196 — a
tight, plausible head-to-ankle span). The Z comparison was inconsistent (85%
negative, high variance) — a red herring produced by an ambiguous camera
angle in the first static-render attempt. **Confirmed by direct visual
inspection of `raw_points_scene.blend`**: Y is genuinely the vertical axis
in Harmony4D's calibration convention, and X-Z is the ground plane — and Y
increases *downward* (common in vision pipelines, since image-space Y also
increases downward). Neither our triangulation nor the raw calibration data
is "wrong" — it's just a coordinate convention `export_freemocap_format.py`
never corrected for.

**Fix applied**: in this folder's `export_freemocap_format.py`, remapped
`(X, Y, Z) -> (X, Z, -Y)` right after loading the triangulated data — a
proper 90-degree rotation about X (determinant +1, not a mirror — doesn't
touch left/right chirality). Verified numerically: exported
`mediapipe_body_3d_xyz.npy` now has `nose_Z > ankle_Z` as expected.

**Finding #2**: applied the fix, rebuilt the rig (`multiperson_output_trial4cam_fixed.blend`),
re-rendered — **the visible output was unchanged**, identical broken/tiny
figure in the identical spot. This means the axis fix, while real and
necessary, was not sufficient. **The FreeMoCap addon re-derives its own
orientation internally** (`put_skeleton_on_ground()`, built from heel/toe/
ankle cross products) rather than trusting the input's coordinate
convention — so it silently re-introduces the flip regardless of what's fed
into it. This is the same bug class flagged (and never fixed) all the way
back in `multiperson_3d_test/README.md`'s original CMU Panoptic test — now
precisely localized to a specific function inside
`ajc27_freemocap_blender_addon`, rather than being a vague "something about
orientation" note.

**Net result of today's rigging investigation**: one genuine bug found and
fixed (Harmony4D's Y-down axis convention — kept, since it's correct
regardless of the second bug), one bug precisely localized but not yet
fixed (the addon's internal `put_skeleton_on_ground()` logic). The second
one needs actually reading that function's source, not just probing from
outside — a job for next session.

## Next session

1. **Fix the addon's internal orientation derivation.** Read
   `ajc27_freemocap_blender_addon`'s `put_skeleton_on_ground()` (and whatever
   heel/toe placeholder logic feeds it — see `export_freemocap_format.py`'s
   `HEEL_OFFSET_MM`/`TOE_OFFSET_MM` constants) to understand exactly how it
   derives "up" from the data, and why it flips even correctly-oriented
   input. `raw_points_scene.blend` and the two render scripts above are
   reusable for verifying any fix attempt without re-running the whole
   triangulation pipeline.
2. Open question, still unresolved: keep extending human review to the
   remaining 16 cameras (coverage upside is probably small now, given 99%+
   on just 4), or leave identity review at 4 cameras as "good enough" once
   the rigging bug is fixed.
