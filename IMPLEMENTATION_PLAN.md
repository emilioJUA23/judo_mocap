# Implementation Plan — Judo MoCap POC

Goal: prove out capturing judo training/randori with ordinary cameras and
converting it into 3D animation (via FreeMoCap) that a coach can rotate, slow
down, and study frame-by-frame — for kuzushi, entries, throws, and groundwork.

This plan covers software work **and** the physical/logistical prep, since for
this POC the venue, cameras, and dojo scheduling are as much the critical path
as the code.

---

## Phase 0 — De-risk before buying anything (1–2 days, solo person)

FreeMoCap's tracking (MediaPipe-based) is proven for **single-person** movement.
Judo is two people in constant contact and mutual occlusion — that's the single
biggest unknown. Do not proceed to venue/hardware spend until this is answered.

- [x] **Cheap pre-check (no cameras needed): 2D multi-person tracking on found
      footage.** Ran MediaPipe's multi-person `PoseLandmarker` (`num_poses=2`) on a
      public instructional clip (ippon-seoi-nage, lateral + frontal angles).
      **Result: negative.** Two people were correctly separated in only ~5% of
      frames; common failure modes were a fully dropped skeleton (esp. once someone
      is on the ground) and skeletons that fuse limbs from both people into one.
      Frontal angle (more silhouette overlap) was worse than lateral (0% vs. ~11%
      two-person frames). Full writeup: `experiments/2d_tracking_test/README.md`.
- [x] **Follow-up: does a different multi-person model do better?** Ran the same
      two clips through **YOLO11x-pose** (top-down: detect each person's box first,
      then pose per box — vs. MediaPipe's bottom-up part-association, which is what
      produced the fused/chimera skeletons). **Result: much better.** Two-person
      frames went from 11%→75% (lateral) and 0%→45% (frontal), with exactly 2
      stable track IDs across each clip and no identity swaps between uke/tori.
      Visually confirmed clean, separated, non-fused skeletons on the exact frames
      where MediaPipe fused two people into one. Remaining weak spot: pose quality
      for a person on the ground still degrades regardless of tracker (both models
      struggle with non-upright poses) — a separate problem from the identity/
      occlusion one. Full writeup: `experiments/2d_tracking_test/README.md`.
      **This reopens fallback option 1 (swap the tracker) as the leading path** —
      see updated fallback list below.
- [x] **Round 3: sanity-check on a second, unrelated video.** Reran the YOLO
      tracker on a different instructional clip (o-soto-gari, different judoka,
      lower resolution). Result: 74% two-person accuracy, consistent with Round 2's
      75% (lateral) — the earlier result generalizes rather than being a fluke of
      one clip. Full writeup: `experiments/2d_tracking_test/README.md`.
- [x] **Round 4: a much harder technique (soto-makikomi, a wrap-around sacrifice
      throw), also used to validate the Dockerized pipeline on a fresh clip.**
      Result: 56% two-person accuracy (down from 74-75% on standing throws) and,
      for the first time, **identity was not stable** — track ID switched
      (`[1,2,3,4]` instead of a clean `[1,2]`) because the two bodies fully merge
      into one bounding box during the wrap and the ground landing, so ByteTrack
      can't keep both identities alive through that gap. Confirms the
      ground/full-overlap weak spot compounds with the identity problem when a
      technique forces both at once. Docker reproduced identical accuracy to the
      native run (same 112/200, same ID pattern), just ~7.4x slower (4m26s vs.
      36s) — confirms the container is correctness-neutral, only slower
      (CPU-only, no MPS passthrough, as already documented). Full writeup:
      `experiments/2d_tracking_test/README.md`.
- [x] **Round 4b: traced the identity switch and found something worse than
      expected.** Re-cutting the clip to rule out a leading-footage artifact
      didn't fix it (still 4 IDs) — but tracing hip-center position frame by
      frame through the merge/split revealed ByteTrack doesn't just *drop and
      reacquire* an ID after full occlusion, it can **silently swap which
      physical person a label refers to** the instant a merged blob splits back
      into two detections (one label's trajectory jumps ~70px in a single frame
      while another label picks up the smooth continuation). This is worse than
      a gap: nothing in the frame-count stats signals it happened. Hand-corrected
      this specific clip's labels against the source footage
      (`experiments/2d_tracking_test/fix_id_swap.py`) to confirm the diagnosis.
      **Implication for the real pipeline: a re-ID step (e.g. appearance/
      embedding matching, not just motion/IOU) is likely required, not optional,
      for any clip with a full-occlusion merge event** — a per-frame ID-count
      check alone isn't enough to catch this failure mode. Full writeup:
      `experiments/2d_tracking_test/README.md`.
- [x] **Can FreeMoCap's Blender addon (`ajc27_freemocap_blender_addon`) even
      hold 2 people in one scene?** Tested with real multi-person, multi-camera
      footage (CMU Panoptic Studio, public dataset — see
      `experiments/multiperson_3d_test/README.md`), not a synthetic stand-in.
      **Result: the underlying mechanism works** — bypassing the addon's
      single-person-oriented entrypoint (which force-clears the whole scene on
      every call) and driving its `MainController` directly per person
      produces two correctly separated, non-colliding rigs in one file. **But
      3 real bugs are still open**: both people get independently re-centered
      to the same world origin (losing their true relative positions), and
      one rig renders inverted/upside-down with anatomically broken legs —
      likely because our placeholder heel/toe geometry (needed since we have
      no real foot tracking) uses a fixed world-axis offset instead of each
      person's actual facing direction. Not fixed yet — deliberately parked
      to revisit once we're designing the real pipeline rather than iterating
      on found footage.
- [ ] Install FreeMoCap from the vendored clone (`freemocap/`) on the dev machine,
      following its README quickstart (`pip install -e .`, Python 3.12 conda env).
- [ ] Run the stock single-camera / webcam demo to confirm the toolchain works at all
      (drivers, GUI, MediaPipe model download, etc.).
- [ ] With just 2 webcams (borrowed/whatever is on hand) and **one person**, do a full
      calibration + capture + process + Blender-export cycle end to end, to learn the
      workflow and timing before judo-specific complexity is added.
- [ ] Repeat with **two people standing close and grappling hands/gripping a lapel**
      (no throws yet) — the minimum test of the actual risk. Inspect whether:
      - both skeletons are tracked and stay correctly assigned (not swapped) when
        the two people cross/occlude each other,
      - tracking quality degrades badly when one body is partially behind the other.
- [ ] Decision point: if two-person tracking is unusable, work through the fallback
      options below, **in order**, before committing to the full camera rig and dojo
      time.

### Fallback options if two-person tracking fails

Try these roughly in order of increasing cost/complexity — stop as soon as one
gives usable results:

1. **Swap the 2D pose tracker, keep the rest of the FreeMoCap pipeline. Validated
   promising on found footage (see Phase 0 follow-up above) — try this first.**
   The weak link was `skellytracker`'s MediaPipe-based 2D tracking, not the
   calibration/triangulation stack (`aniposelib`) around it. MediaPipe Pose's
   bottom-up part-association wasn't built to ID two overlapping bodies and
   produced fused/chimera skeletons on contact. Swapping in a top-down,
   multi-person-native 2D pose model (tested: YOLO11x-pose; RTMPose/AlphaPose are
   similarly-structured alternatives worth comparing) took two-person frame
   accuracy from 0-11% to 45-75% on the same footage, with stable person identity
   across frames. If `skellytracker` can be pointed at a different tracker/model
   (or the 2D keypoints can be produced upstream and fed into `aniposelib`
   directly, bypassing `skellytracker`), this fixes the core problem with the
   *same* cameras and *no new hardware spend*. Cost: real engineering time to
   patch/integrate; ground/newaza pose quality was still weak even with the
   better tracker (see Phase 0 follow-up) — may need its own fix or v1 scope
   exclusion regardless of which tracker is used.
2. **Scope down to standing techniques only.** Restrict capture to kuzushi/entries
   where bodies aren't yet fully merged (before the throw commits), and treat
   groundwork/clinch fighting as out of scope for v1. No new cost, but narrows
   what the POC actually proves — may still be enough to be useful to a coach.
3. **Wearable IMU motion capture** (e.g. Xsens, Rokoko, Perception Neuron). Each
   judoka wears a sensor suit; tracking is per-person and physically immune to
   visual occlusion, so grip fighting/groundwork stop being a problem by
   construction. This is the most reliable technical fix for judo specifically.
   Cost: real hardware spend (suits commonly run low-thousands to tens of
   thousands of dollars each), a suit worn under/over a judogi may be impractical
   during live grappling (bulk, sensor damage risk, judoka comfort/safety), and
   it's no longer a "just point cameras at it" POC — different equipment,
   different session logistics, different vendor SDK to integrate.
4. **Commercial markerless mocap built for multi-person/sports** (e.g. Theia3D,
   Move.ai). Already validated for contact/multi-person scenarios, so lower
   engineering risk than patching FreeMoCap ourselves. Cost: licensing fees,
   less control over the pipeline, vendor lock-in — cuts against the "free/open"
   framing of this POC, so treat as a last resort or a v2 decision once we know
   the open-source path is truly a dead end.

---

## Phase 1 — Physical preparation

### 1. Space / venue
- [ ] Confirm access to a dojo mat area (or equivalent open, matted space) that can be
      reserved for uninterrupted capture blocks — calibration + re-shoots take longer
      than expected the first few times.
- [ ] Capture volume: mark out (tape) a target zone, e.g. 3m x 3m x 2m, that all
      cameras can cover simultaneously — this is your usable tracking volume, throws
      that leave it won't be captured in 3D.
- [ ] Even, diffuse lighting across the volume — avoid harsh overhead spot lighting,
      backlit windows, and moving shadows; motion-tracking degrades badly with glare
      off the mat or strong contrast/shadow edges. FreeMoCap's own docs stress that
      a room that *looks* bright to human eyes can still be too dim for the
      camera — human vision adapts to lighting in a way cameras don't; a space near
      windows in daylight is their reference case. Don't trust "it looks fine in
      here," check the actual exposure setting (see camera section below).
- [ ] Plain, non-reflective background/walls where possible within camera frames
      (busy backgrounds and mirrors — common in dojos — hurt pose tracking; check
      whether wall mirrors are in any camera's field of view and cover/reposition
      cameras if so).
- [ ] Flooring/mat color: check contrast between the mat color and the judogi being
      worn (a white judogi on a light mat, or blue-on-blue, is harder to segment
      visually) — this is a "notice and work around" item, not a control we have,
      but worth an early test-clip check.

### 2. Cameras
- [ ] Minimum 2 cameras; **3–4 recommended** for judo specifically, since with only
      2 cameras a grip/clinch between two bodies will fully occlude keypoints from at
      least one camera — more angles = more chances a joint is visible somewhere.
      (FreeMoCap's own docs: "two or more cameras (three or more is best)" — [Mocap
      Tips and Tricks](https://docs.freemocap.org/documentation/detailed-setup.html).)
- [ ] Camera angle: **40-60 degrees between each camera from the subject's
      viewpoint** — this is FreeMoCap's own recommendation, not a guess. Don't place
      cameras too close together (they add little information) or directly opposite
      each other. ([Multi-Camera Calibration
      Guide](https://docs.freemocap.org/documentation/multi-camera-calibration.html))
- [ ] Use identical or near-identical camera models if possible — simplifies
      calibration and keeps frame rate/resolution consistent.
- [ ] Frame rate: judo throws are fast (a hip throw can complete in well under a
      second) — target **60fps minimum**, higher if the cameras/lighting support it,
      to avoid motion blur and to get enough samples of the throw. Standard 30fps
      webcams will likely blur/skip the explosive part of a throw. (General
      markerless mocap guidance also lands in the 60-120fps range depending on
      application — see Sources below.)
- [ ] Resolution: 1080p is a reasonable floor; higher resolution helps 2D tracking
      accuracy but increases processing time and storage — don't default to 4K
      without confirming the pipeline handles it in reasonable time.
- [ ] **Connect cameras directly to the capture computer — FreeMoCap explicitly
      recommends against USB hubs**, not just "plan for a powered one." This caps
      how many cameras a given machine can support by its number of USB
      controllers/ports, not something a hub works around — confirm the capture PC's
      real camera capacity before the shoot day, not during it.
- [ ] Mounting: rigid tripods (not handheld, not clamps that can drift) — cameras
      must stay perfectly still for the whole session once calibrated. Moving a
      camera invalidates calibration for the rest of that session.
- [ ] Camera placement: spread around the capture volume at different angles/heights
      per the 40-60° guidance above (not all at the same height, not directly
      opposite each other) to maximize keypoint visibility from some angle at all
      times — plan positions on paper or with a phone-and-tape-measure walkthrough
      before shoot day.
- [ ] Frame the subjects to occupy as much of each camera's field of view as
      practical — FreeMoCap's docs note this directly improves tracking data
      quality, which trades off against capture volume size (a wider shot covers
      more mat but shrinks the judoka in-frame).

### 3. Calibration equipment
- [ ] A printed/mounted **Charuco calibration board** (FreeMoCap's calibration
      workflow — via `aniposelib` — is board-based). FreeMoCap's docs recommend a
      **5x3 board for most applications** (fewer/larger squares, trackable from
      farther away than the denser 7x5 alternative) — use their provided PDF
      template. Print it rigidly flat (mounted on foam board or cardboard) — a
      floppy/curled printout will make calibration worse; for larger spaces, use
      poster board or their multi-page assembly template (be precise when cutting
      and joining pieces).
- [ ] Calibration recording procedure (per FreeMoCap's own guide): move the board
      through the capture volume so it's visible to **at least two cameras at once**
      for **5-10 seconds per camera pair**, tilting it up/down to avoid glare
      washing out the pattern, until every camera has shared board views with at
      least one other camera. Practice this — a rushed or incomplete calibration
      pass is a common source of bad 3D reconstruction.
- [ ] Plan to **recalibrate every session** (and any time a camera is bumped) —
      calibration isn't a one-time setup.

### 4. People / wardrobe
- [ ] Recruit 1 judoka for Phase 0 solo tests, then 2 for paired tests.
- [ ] If possible, use judogi with color/contrast that stands out from the mat and
      background (this is a "choose what you can" item — most dojos won't have
      judogi picked for computer vision, so just note it and adjust camera exposure/
      lighting instead if contrast is poor). FreeMoCap's own guidance echoes this
      generally: contrast subject against background, and prefer tighter-fitting
      clothing that exposes joints (elbows, knees) over baggy clothing that obscures
      them — direct tension with a real judogi, which is loose by design; treat as
      an accepted limitation rather than something to fix.
- [ ] Brief participants on the calibration-then-hold-still protocol, and on staying
      inside the taped capture volume as much as possible during drills.
- [ ] Camera exposure: FreeMoCap recommends setting exposure to **-6 or lower
      (better results at -7/-8)** in the capture GUI — short exposure time reduces
      motion blur, which matters even more for judo's fast throws than for the
      general case their docs are written for.

### 5. Compute
- [ ] A capture/processing PC with a reasonably modern GPU (MediaPipe-based tracking
      is much faster with GPU acceleration) and enough **direct USB ports** for the
      chosen camera count — see the "no hubs" note above; this is a real constraint
      on camera count, not just a performance nice-to-have. Confirm free disk space:
      multi-camera 60fps 1080p+ video for several takes adds up fast (plan for tens
      of GB per session).
  Windows or Linux is the best-supported path for FreeMoCap/skellycam; if the
      capture machine is a Mac, verify camera/webcam compatibility and performance
      first — this is a known rough edge for multi-camera USB capture on macOS.
- [ ] Blender installed on whichever machine will be used to review the animated
      output (this can be a different, non-capture machine).

### Sources for this section

- [FreeMoCap: Mocap Tips and Tricks](https://docs.freemocap.org/documentation/detailed-setup.html) — lighting/exposure, camera count, clothing/contrast, background
- [FreeMoCap: Multi-Camera Calibration Guide](https://docs.freemocap.org/documentation/multi-camera-calibration.html) — camera angles, Charuco board spec, calibration recording procedure
- [FreeMoCap: Calibration Troubleshooting](https://docs.freemocap.org/documentation/calibration-troubleshooting.html)
- General markerless mocap frame-rate/lighting norms cross-checked against: [A conceptual framework and review of multi-method approaches for 3D markerless motion capture in sports and exercise](https://www.tandfonline.com/doi/full/10.1080/02640414.2025.2489868), [Evaluation of 3D Markerless Motion Capture Accuracy Using OpenPose With Multiple Video Cameras](https://www.frontiersin.org/articles/10.3389/fspor.2020.00050)

---

## Phase 2 — Software setup

- [ ] Create the Python env (3.12 recommended) and install FreeMoCap from
      `freemocap/` per its README (`pip install -e .`).
- [ ] Confirm `skellycam` detects and can simultaneously stream all cameras planned
      for the shoot, at the target resolution/fps, before shoot day.
- [ ] Obtain/print the correct Charuco board matching FreeMoCap's calibration config.
- [ ] Do a dry run of the full pipeline (calibrate → record → process → view in
      `skelly_viewer` → export to Blender) with throwaway footage, to catch config
      issues (paths, camera IDs, GUI quirks) before using judoka's time.

---

## Phase 3 — Capture protocol (per session)

1. Set up cameras on tripods at planned positions; do not move once calibrated.
2. Check lighting, and that no mirrors/reflective surfaces are in frame.
3. Run and save a calibration recording (Charuco board through the volume).
4. Process calibration and sanity-check reprojection error before recording any
   judo footage — if calibration quality is poor, redo it now, not after the
   session.
5. Record short, focused clips rather than one long take: e.g. one clip per
   technique/drill repetition. Easier to process, easier to discard bad takes,
   easier for a coach to later find "the third o-goshi rep."
6. Log a simple session sheet per clip (technique name, judoka(s), take number,
   any issues noticed like someone stepping outside the volume) — this metadata
   is easy to lose track of otherwise and hard to reconstruct later.
7. Keep raw multi-camera video even after processing, in case reprocessing with
   improved settings is needed later.

---

## Phase 4 — Processing & review pipeline

- [ ] Run FreeMoCap's processing pipeline (2D tracking → triangulation →
      `skellyforge` smoothing → 3D skeleton) on each recorded clip.
- [ ] Spot-check output in `skelly_viewer` before exporting to Blender — cheaper to
      catch a bad take here.
- [ ] **Mandatory: for any clip where tracking drops to 1 detected person for a
      stretch (a full-occlusion merge event), a human must visually verify identity
      continuity across that gap before trusting the tracked data.** Confirmed in
      Phase 0 Round 4b that a two-person tracker can silently swap which label
      refers to which person right as a merge splits back into two, with nothing in
      the frame-count/ID-count stats revealing it — automated checks alone aren't
      sufficient. See `experiments/2d_tracking_test/README.md` for the concrete
      example and `fix_id_swap.py` for what a manual correction looks like.
- [ ] Export to Blender via `ajc27_freemocap_blender_addon` for the clips worth
      keeping.
- [ ] Establish a lightweight review workflow for coaches: what format do they
      actually want to look at this in (Blender directly, a rendered turntable
      video, side-by-side with the original footage)? This is a product question,
      not just a technical one — figure out early what "useful for study" means to
      the coach, since raw skeleton animation in Blender may not be it on its own.

---

## Known risks / open questions to track

| Risk | Why it matters | Mitigation / next step |
|---|---|---|
| Two-person tracking may not separate/track grappling judoka reliably | Core to whether this POC is viable at all for judo (vs. solo drills only) | Phase 0 spike, before any hardware spend; see [Fallback options](#fallback-options-if-two-person-tracking-fails) |
| Fast throws (< 1s) at low fps → motion blur / missed frames | Loses exactly the moment (kuzushi → throw) coaches most want to study | Use 60fps+ cameras; validate in Phase 0 |
| Occlusion during clinch/groundwork | Missing keypoints = broken/jittery skeleton segments | 3-4 camera angles instead of 2; camera placement planning |
| Silent identity swap after a full-occlusion merge (not just a dropped ID — confirmed in Round 4b, see Phase 0) | Two people's tracked trajectories can get crossed with no signal in per-frame stats that it happened; corrupts any downstream analysis silently | Add a re-ID step (appearance/embedding matching) for clips with a full-merge event, not just an ID-count check; manual QA on any clip where detections drop to 1 person for a stretch |
| Capture volume vs. mat size | Judo drills can range widely; players may exit tracked volume | Tape/mark a target volume; brief participants; accept technique-specific volume choices (e.g. throws only, not full randori, for v1) |
| Calibration drift | Any camera bump invalidates the whole session's 3D data | Rigid tripods; recalibrate every session; sanity-check reprojection error before recording |
| USB bandwidth with 3-4+ cameras | Dropped frames / desync ruin triangulation | Test full camera count together before shoot day; powered hub |
| Mirrors / busy dojo background in frame | Confuses pose tracking | Site walkthrough before shoot day |
| AGPLv3 license | Only matters if this grows beyond an internal POC into something distributed/hosted | Revisit if/when productizing |

---

## Suggested milestones

1. **Phase 0 complete**: two-person tracking risk answered — go/no-go for judo
   applicability.
2. **First full session**: one judoka, solo drills (e.g., uchikomi, solo footwork),
   captured, processed, and reviewed in Blender.
3. **First paired session**: two judoka, standing throws only (no groundwork yet),
   captured and processed.
4. **Coach review loop**: get real feedback from a coach on the Blender/animation
   output format, iterate on what "useful for study" means.
5. **Stretch**: groundwork/newaza capture, larger capture volume, more cameras.
