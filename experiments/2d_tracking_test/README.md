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

## Interpretation (MediaPipe result alone)

This confirms the Phase 0 risk was justified: MediaPipe's multi-pose tracker is not
usable for two-person judo capture as-is, even in the relatively "easy" case of
standing grip fighting/entries (not full newaza).

## Round 2: does a different multi-person model do better?

`track_2person_yolo.py` runs the same two clips through **Ultralytics YOLO11x-pose**
(`yolo11x-pose.pt`) instead, using its built-in ByteTrack tracker for per-person
identity across frames. YOLO-pose is architecturally different from MediaPipe's
approach: it's **top-down** (run person *detection* first to get a bounding box per
person, then estimate pose independently inside each box) rather than
**bottom-up**/part-association (detect all keypoints in the whole image, then guess
which ones belong to which person — this is the step that produced MediaPipe's
"chimera" skeletons). The hypothesis: separating people at the detection stage,
before pose estimation, should be much more robust when bodies overlap.

### Results

| Clip | Frames | 0 people | 1 person | 2 people | Track IDs seen |
|---|---|---|---|---|---|
| lateral (4-7s) — MediaPipe | 75 | 6 | 61 | 8 (11%) | n/a (no persistent ID) |
| lateral (4-7s) — **YOLO11x-pose** | 75 | 3 | 16 | **56 (75%)** | `[1, 2]` — stable, no switches |
| frontal (40-43s) — MediaPipe | 75 | 1 | 74 | 0 (0%) | n/a |
| frontal (40-43s) — **YOLO11x-pose** | 75 | 0 | 41 | **34 (45%)** | `[1, 2]` — stable, no switches |

Confirmed visually on the exact frames where MediaPipe produced a fused chimera
skeleton (frame 35 of both clips): YOLO cleanly separates both people into correct,
distinct, non-fused skeletons, and holds exactly 2 track IDs for the whole clip in
both cases — no identity swapping between uke/tori through the grip-fighting and
throw.

Remaining weak spot: **the person on the ground**. At frame 60 of the lateral clip
(right after the throw lands), YOLO detects "2 people" and assigns 2 IDs, but the
downed person's keypoints collapse/misplace onto the standing person's region
rather than tracing the actual prone body — the bounding box/identity separation
works, but per-person pose quality still degrades badly for non-upright poses. This
matches MediaPipe's failure mode in the same spot and suggests it's a property of
common pose-model training data (mostly upright people), not specific to either
tracker.

## Interpretation

Swapping the 2D tracker (fallback option 1 in `IMPLEMENTATION_PLAN.md`) works far
better than the MediaPipe-only result suggested — this reopens option 1 as the
leading path, rather than jumping straight to wearable IMU suits or paid
commercial mocap. Two things still worth validating before committing:

1. **Real synchronized cameras instead of found footage** — physical multi-camera
   setups can choose angles specifically to minimize simultaneous full-body overlap
   (the lateral-vs-frontal gap here, 75% vs 45%, already shows angle choice matters
   a lot), which found footage can't test.
2. **Ground/newaza pose quality** — both trackers struggled once a person is down,
   independent of the multi-person identity problem. This may need a
   ground-pose-specific fix (different model, fine-tuning, or accepting degraded
   newaza fidelity as an out-of-scope limitation for v1) regardless of which tracker
   wins on standing work.

Integrating a top-down tracker like YOLO-pose (or similarly-structured RTMPose) in
place of `skellytracker`'s default MediaPipe wrapper, feeding its per-person 2D
keypoints into `aniposelib` for triangulation, is now the recommended next
engineering step — see updated Phase 0 checklist in `IMPLEMENTATION_PLAN.md`.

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

## Round 3: a second, independent video (different technique, lower resolution)

To check the YOLO result wasn't a fluke tied to one clip, ran the same
`track_2person_yolo.py` against a second, unrelated instructional video.

### Source material

- Video: `https://www.youtube.com/watch?v=c-A_nP7mKAc`, downloaded via `yt-dlp`.
  YouTube only served format 18 for this video at the time (a known `yt-dlp`/YouTube
  "SABR-only streaming" quirk — see the tool's warning output), so this clip is
  **640x360 @ 25fps**, noticeably lower resolution than Round 1/2's 1920x1080.
- Clip extracted: `clip2_05_09.mp4` (0:05–0:09, 4 seconds / 100 frames), showing
  **O-soto-gari** (a different throw than the seoi-nage clips above), a different
  pair of judoka, different camera/production.

### Results

| Clip | Frames | 0 people | 1 person | 2 people | Track IDs seen |
|---|---|---|---|---|---|
| clip2 (5-9s) — YOLO11x-pose | 100 | 3 | 23 | **74 (74%)** | `[1, 2]` — stable, no switches |

74% two-person accuracy, in line with Round 2's lateral-angle result (75%) despite
much lower source resolution, a different technique, and different people —
evidence the earlier result generalizes rather than being specific to that one
clip. Visual inspection (frame 50, mid-grip entry into o-soto-gari) again shows
clean, correctly separated, non-fused skeletons with exactly 2 stable IDs
throughout.

## Round 4: a much harder technique (soto-makikomi), and testing via Docker

Soto-makikomi is a sacrifice/wrap-around throw — tori wraps uke and both fall to
the ground together, spending a large fraction of the technique with the two
bodies' silhouettes fully merged from the camera's point of view (harder than any
clip tested so far). Also used this run to check the Dockerized pipeline
(`Dockerfile`) on a fresh clip rather than the one it was smoke-tested against.

### Source material

- Video: `https://www.youtube.com/watch?v=bWG9O1BVKtQ`, downloaded via `yt-dlp`
  (again served format 18 only — 640x360 @ 25fps).
- Clip extracted: `clip3_soto_makikomi_31_39.mp4` (0:31–0:39, 8 seconds / 200
  frames) — longer than prior clips since the technique itself takes longer.

### Results

| Run | Frames | 0 people | 1 person | 2 people | Track IDs seen | Wall time |
|---|---|---|---|---|---|---|
| native venv (MPS) | 200 | 1 | 87 | **112 (56%)** | `[1, 2, 3, 4]` — **switched** | 36s |
| Docker (CPU-only) | 200 | 1 | 87 | **112 (56%)** | `[1, 2, 3, 4]` — **switched** | 4m26s |

**Docker vs. native:** identical detection counts and identical track ID pattern —
the container reproduces exactly the same accuracy as native, just ~7.4x slower
wall-clock (266s vs 36s), consistent with the documented CPU-only-in-Docker
limitation (no MPS passthrough) rather than any behavioral difference.

**Accuracy vs. prior rounds:** 56% two-person frames is worse than Round 2/3's
74-75% (though still far better than MediaPipe's 0-11%), and for the first time
**track identity was not stable** — 4 distinct IDs appeared instead of 2, meaning
ByteTrack lost and re-acquired at least one person mid-clip (visually confirmed:
during the wrap and immediately after landing, the two bodies fully merge into a
single detected bounding box for a stretch of frames — see frame 120, "people=1"
— so there's no way to keep 2 identities alive through that gap; a new ID gets
assigned once they separate again). This is the two-person identity/occlusion
problem and the ground-pose-quality problem compounding each other: soto-makikomi
forces both at once (full-body overlap, then both on the ground) rather than one
at a time like the standing throws tested in Rounds 1-3.

### Reproducing via Docker

```
docker build -t judo-mocap-2d-tracking .
docker run --rm -v "$(pwd):/data" -w /app judo-mocap-2d-tracking \
    -c "python track_2person_yolo.py /data/clip3_soto_makikomi_31_39.mp4 /data/out.mp4"
```

### Blender note for this round

`build_blender_scene.py` originally hardcoded exactly 2 track IDs (`"1"`, `"2"`);
generalized it to derive whatever IDs actually appear in the JSON and assign each
its own color from a palette (see script). This is deliberate, not just a bug fix:
when ByteTrack reassigns a new ID after losing a person, the Blender skeleton for
that person visibly "changes color" at that frame rather than silently continuing
as if nothing happened — the identity switch found above is visible directly in
the Blender scene, not just in the frame-count table.

### Round 4b: re-cut the clip to rule out leading footage, found something worse instead

Hypothesis going in: the 4-ID result was caused by a leftover previous
interaction bleeding into the first ~1.5s of the 0:31-0:39 cut. Re-cut to
0:32.5-0:39 (`clip3_soto_makikomi_325_39.mp4`, 162 frames) and reran — **the
hypothesis didn't hold**. Still 4 distinct IDs (`[1, 2, 3, 7]`), and accuracy was
if anything slightly worse (77/162 = 47.5% two-person frames). Confirmed via
`docker run` again too (identical 77/162 result, 3m35s) — Docker vs. native
parity continues to hold.

Traced each ID's frame range and found something more interesting than a simple
"dropped and reacquired" story:

| ID | Frames present |
|---|---|
| 1 | 0-99 |
| 2 | 24 only |
| 3 | 27-121 |
| 7 | 101-161 |

Frames 85-98 collapse to a single detection (both judoka fully merged into one
bounding box — the wrap). Checking hip-center position frame-by-frame through the
merge/split (frames 96-103): the "id 3" label's own trajectory drifts smoothly
from (349,206) at frame 96 to (365,230) at frame 98 — then at frame 99 **jumps
~70px** to a completely different position (309,189) in a single frame, while a
reactivated "id 1" appears *right where id 3's smooth trajectory left off*
(18px away). That's not a clean drop-and-reacquire; it's ByteTrack's motion-based
matching **swapping which physical person the label "3" refers to** at the exact
moment the merged blob splits back into two detections — a worse failure mode
than losing an ID, since it happens silently with no gap to signal that anything
went wrong.

Confirmed against the actual footage (not just the position data) which physical
person is which, and hand-corrected the labels with `fix_id_swap.py`:

- old id 1 (frames 0-99), old id 3 *for frames ≥101* (101-121) → person **"1"**
- old id 2 (frame 24), old id 3 *for frames <101* (27-100), old id 7 (101-161)
  → person **"2"**

This is a one-off, hand-verified fix specific to this clip's specific swap, not
a general algorithm — documented as such in the script. A real pipeline would
need actual re-identification (e.g. appearance/embedding-based re-ID) to catch
this kind of swap automatically; ByteTrack here only uses motion/IOU matching,
which is exactly why a full-occlusion merge-then-split can fool it. Re-rendered
the video from the corrected JSON (`render_from_keypoints.py`, draws overlays
from saved keypoints instead of live inference) and rebuilt the Blender scene
(`clip3b_corrected_video.mp4`, `clip3b_corrected_skeleton.blend`) — both now show
2 consistent, non-flickering identities for the whole clip.

**Takeaway:** the two-person occlusion problem isn't just "sometimes drops to 1
detection" (bad enough on its own) — full occlusion followed by re-separation can
silently swap which label refers to which person, with no signal in the frame-count
stats alone that it happened. Any real pipeline built on this tracker needs either
a re-ID step or manual QA on clips with a full-merge event, not just a check that
track-ID *count* stayed at 2.

**Process implication — this needs to be a standing rule, not a one-off fix:**
this swap was only caught because a human (not the tooling) watched the actual
footage and noticed the labels didn't match what they were seeing. Nothing in
`track_2person_yolo.py`'s own output — frame counts, "2 people detected", even a
consistent-looking small set of track IDs — would have flagged it on its own; a
merge-then-split can produce output that *looks* clean in the stats while being
wrong. **Any clip where detections drop to 1 person for a stretch (a full-occlusion
merge event) needs a human to visually verify identity continuity across that gap
before the tracked data is trusted** — this should be a required QA step in the
capture pipeline, not something we only do when a mismatch happens to catch our
eye. Automating this away later (via appearance-based re-ID) is possible but not
yet built; until it is, treat human verification as mandatory for any clip with a
merge event, not optional spot-checking.

## Sending the YOLO result into Blender

`export_keypoints.py` dumps YOLO's raw per-frame, per-track 2D keypoints (pixel x, y,
confidence) to JSON. `build_blender_scene.py` reads that JSON and builds a Blender
scene: one small sphere per joint per person, keyframed per frame, connected by
cylinder "bones" that auto-track between joints via Copy Location + Stretch To
constraints (so bones never need their own keyframes).

**This is not a 3D reconstruction.** YOLO-pose (like MediaPipe here) only outputs 2D
pixel coordinates — no depth channel. Every joint is placed on a single flat plane
(scene Y=0); what you get is the tracked 2D motion re-expressed as a Blender
animation, useful for scrubbing/reviewing the tracked motion in a 3D tool, not a
faithful 3D pose. Real 3D animation still requires FreeMoCap's calibrated
multi-camera triangulation pipeline (see "On attempting 3D" above and
`IMPLEMENTATION_PLAN.md`) — that's the next real milestone, not this.

Frames where a joint wasn't detected are simply left un-keyframed, so Blender
interpolates smoothly across the gap rather than snapping to the origin.

```
.venv/bin/python export_keypoints.py clip_lateral_04_07.mp4 clip_lateral_04_07_keypoints.json
/Applications/Blender.app/Contents/MacOS/Blender --background --python build_blender_scene.py \
    -- clip_lateral_04_07_keypoints.json clip_lateral_04_07_skeleton.blend
open -a Blender clip_lateral_04_07_skeleton.blend
```

In Blender: scrub the timeline (frame range 0-74) or press Space to play. Switch
viewport shading to Material Preview (top-right sphere icon, or `Z` menu) to see the
magenta (person 1) / orange (person 2) coloring — default Solid shading won't show
material colors.

## Reproducing (native venv)

```
cd experiments/2d_tracking_test
python3.13 -m venv .venv && .venv/bin/pip install mediapipe opencv-python ultralytics yt-dlp
# download pose_landmarker_full.task (see track_2person.py header for URL)
.venv/bin/python track_2person.py <clip.mp4> <output_annotated.mp4>
.venv/bin/python track_2person_yolo.py <clip.mp4> <output_annotated.mp4>
```

Video files, extracted frames, downloaded models, and the venv are not committed
(see `.gitignore`) — only the scripts and this write-up.

## Dockerized version

A lot got installed directly on the host machine over the course of this spike
(Homebrew ffmpeg/yt-dlp/Blender, a Python venv with mediapipe/opencv/ultralytics/
torch, ~250MB of downloaded model weights). `Dockerfile` packages the tracking
side of that (not Blender — see below) into a portable, reproducible image, so
this doesn't only work on "this Mac, as currently configured."

**What's in the image:** Python 3.12, `ffmpeg`, `yt-dlp`, and pinned
`mediapipe`/`ultralytics`/`opencv` versions (see the Dockerfile's comments for
where those pins had to drift from the native macOS versions and why — mostly
Linux/arm64 wheel availability). Both model weight files
(`pose_landmarker_full.task`, `yolo11x-pose.pt`) are fetched **at build time**, so
the image is fully usable offline afterwards — the only thing that needs network
access at *run* time is `yt-dlp`, to fetch new source videos.

**Build and run:**

```
docker build -t judo-mocap-2d-tracking .
docker run --rm -v "$(pwd):/data" -w /app judo-mocap-2d-tracking \
    -c "python track_2person_yolo.py /data/clip_lateral_04_07.mp4 /data/out.mp4"
```

(`-w /app` so the script finds the model weights baked into the image; input/
output paths point at `/data`, the mounted host directory.)

**Verified, not just built:** ran the container against `clip_lateral_04_07.mp4`
(the same clip Round 2 used) and got byte-for-byte the same numbers — 56/75
frames with both people correctly tracked, track IDs `[1, 2]` stable throughout —
including with `--network none`, confirming the image needs no runtime downloads
for the tracker itself.

**Known limitation — no GPU acceleration in the container.** The native `.venv`
run on this Mac used Apple's MPS GPU acceleration (`torch.backends.mps`). Docker
Desktop on Apple Silicon runs containers in a Linux VM with no GPU/MPS
passthrough, so the containerized version is CPU-only — noticeably slower per
clip. First image build also pulled ~2GB of unused NVIDIA CUDA packages, because
the default PyPI `torch` wheel bundles CUDA deps even on arm64 with no GPU
present; fixed by installing `torch`/`torchvision` from PyTorch's CPU-only wheel
index first (see Dockerfile), which took the image from 6.65GB down to 2.68GB.
Use the container for portability/reproducibility (handing this off to someone
without a Mac, or eventually running on a Linux capture machine) — keep using the
native venv for fast day-to-day iteration on this machine.

**Blender was deliberately left out of the image.** Viewing a `.blend` file
interactively still requires a host GUI either way (no easy path to a usable
Blender viewport from inside a headless Linux container on this Mac without
X11/remote-desktop forwarding, which isn't worth the complexity at this stage).
The headless scene-building step (`build_blender_scene.py`, which only needs
`bpy`, no GUI) could be containerized later using Blender's own Docker image if
that becomes useful — not done here since the immediate ask was the tracking
pipeline.
