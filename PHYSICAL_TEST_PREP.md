# Physical Test Prep Checklist

Everything to gather/do before the first real multi-camera capture session.
This is the action-oriented field checklist; `IMPLEMENTATION_PLAN.md` has the
full rationale and `experiments/*/README.md` have the evidence behind each
item below. Print this or keep it open on the day.

**Context this is built on**: everything tested so far (all of
`experiments/`) used found YouTube footage or public sample datasets — no
uncalibrated/found-footage substitute has been run through this checklist
yet. This physical session is the first real test of the actual pipeline.

---

## 1. Shopping / gather list (hardware)

- [ ] **3-4 cameras**, identical or near-identical models if possible. 2 is a
      hard minimum; 3-4 needed for judo's occlusion (see
      `experiments/2d_tracking_test/README.md`).
- [ ] **Rigid tripods**, one per camera — no handheld, no clamps that can
      drift. A bumped camera invalidates calibration for the rest of the
      session.
- [ ] **Charuco calibration board**: 5x3 squares (FreeMoCap's own
      recommendation — larger squares track from farther away than the
      denser 7x5 option). Print from FreeMoCap's template, mount on rigid
      foam board or cardboard — a floppy printout ruins calibration.
- [ ] **Capture laptop/PC**: modern GPU (MediaPipe/YOLO both benefit a lot
      from GPU accel), Windows or Linux preferred (macOS is a known rough
      edge for multi-camera USB capture — verify camera compatibility first
      if that's the only option available).
- [ ] **Enough direct USB ports for all cameras — no USB hub.** FreeMoCap
      explicitly recommends against hubs; this caps how many cameras a given
      machine can realistically run. Confirm the actual port count before
      the day, not during it.
- [ ] USB cables long enough to reach planned camera positions without strain.
- [ ] Power strip / extension cords for laptop + any supplemental lighting.
- [ ] Tape measure (for camera angle/placement planning) and gaffer tape (to
      mark the capture volume on the mat and secure cables so no one trips).
- [ ] External drive or ample free disk space — multi-camera 60fps 1080p+
      footage adds up fast (tens of GB per session).

## 2. Software prep (before leaving)

- [ ] Install FreeMoCap from the vendored clone (`freemocap/`) — see its
      README quickstart, Python 3.10-3.12 env, `pip install -e .`.
- [ ] Launch the GUI once and confirm it opens without error, models
      download successfully, before relying on it at the venue (may need
      internet the first time; venue wifi may be unreliable).
- [ ] Test **every camera individually** with `skellycam`/the FreeMoCap GUI
      on the actual capture machine — confirm each is detected, streams at
      the target resolution/fps.
- [ ] Test **all cameras streaming simultaneously** on the actual capture
      machine before the session — USB bandwidth problems only show up under
      full load, and this is not something to discover for the first time at
      the dojo.
- [ ] Charge everything: laptop, any wireless cameras, backup battery packs.

## 3. Venue prep

- [ ] Confirm dojo/mat access booked for an **uninterrupted block** —
      calibration + re-shoots reliably take longer than expected the first
      few times.
- [ ] Walk the space beforehand if possible: check for **wall mirrors** in
      any planned camera's field of view (common in dojos, bad for
      tracking) — plan to cover or reposition around them.
- [ ] Check lighting: FreeMoCap's guidance is that a room that *looks*
      bright to the eye can still be too dim for the camera. Prefer daylight
      near windows; otherwise plan supplemental lighting and test exposure
      on-site before the real session.
- [ ] Note mat color vs. judogi contrast — nothing to fix, just something to
      sanity-check on a test clip before assuming it's fine.

## 4. Camera placement plan

- [ ] Mark out the target capture volume on the mat with tape (e.g. 3m x 3m)
      — this is the usable tracking volume; anything outside it won't be
      captured in 3D.
- [ ] Place cameras **40-60° apart** from the subject's viewpoint (FreeMoCap's
      own calibration guidance) — spread across different heights too, not
      all level with each other, not directly opposite each other.
- [ ] Frame the plan so subjects fill as much of each camera's frame as
      practical — this measurably helps tracking quality, but trades off
      against capture volume size. Decide the balance before setup, not
      mid-session.
- [ ] Set camera exposure to **-6 or lower** (better at -7/-8) in the capture
      GUI once cameras are positioned — short exposure reduces motion blur,
      which matters even more for judo's fast throws.

## 5. People / session plan

- [ ] Recruit judoka: **1 for solo tests first**, then 2 for paired tests —
      don't skip straight to two-person capture.
- [ ] Brief participants: hold still and cooperate during the calibration
      pass; stay inside the taped capture volume as much as possible during
      drills.
- [ ] Plan the technique list in advance, prioritized by what we already
      know works:
  1. **Solo drills** (uchikomi, footwork) — full pipeline dry run, lowest risk.
  2. **Standing grip fighting / entries, no throws** — the minimum real test
     of two-person tracking.
  3. **Standing throws** (the technique category validated best in
     `experiments/2d_tracking_test/`, Rounds 2-3: ~74-75% two-person accuracy).
  4. **Ne-waza / groundwork** — treat as experimental/bonus, not something to
     plan the session around. Confirmed workable *some* of the time
     (controlled positions like a pin) but drops out at the tightest control
     moments (Round "newaza" test, ~73% two-person frames but with full
     dropouts at peak control) — see `experiments/2d_tracking_test/README.md`.
     An overhead camera might help but is untested and could trade one
     problem (occlusion) for another (pose models aren't trained on
     bird's-eye views) — don't invest in this for the first physical test.

## 6. Calibration procedure (per session, and after any camera bump)

- [ ] Move the Charuco board through the capture volume so it's visible to
      **at least two cameras at once**, tilting it to avoid glare, for
      **5-10 seconds per camera pair**, until every camera has shared board
      views with at least one other camera. (FreeMoCap's own documented
      procedure — see `IMPLEMENTATION_PLAN.md` Phase 1 for the full citation.)
- [ ] **Check calibration quality (reprojection error) before recording any
      judo footage.** Redo now if it's bad — not after the session.
- [ ] Recalibrate at the start of **every session**, and immediately if any
      camera is bumped mid-session.

## 7. During capture

- [ ] Record **short, focused clips** per technique/repetition rather than
      one long take — easier to process, easier to discard a bad take,
      easier for a coach to find "the third o-goshi rep" later.
- [ ] Keep a simple **session log** per clip: technique name, judoka, take
      number, anything noticed (someone stepped outside the volume, a stumble,
      etc.) — easy to lose track of otherwise.
- [ ] Don't delete raw multi-camera video after processing — keep it in case
      reprocessing with improved settings is needed later.

## 8. Processing & QA (after capture)

- [ ] Back up raw footage before doing anything else.
- [ ] Run the processing pipeline, spot-check output in the viewer before
      exporting to Blender.
- [ ] **Mandatory: for any clip where 2D tracking drops to 1 detected person
      for a stretch (a full-occlusion merge event), manually verify identity
      continuity across that gap before trusting the data.** Confirmed this
      session (`experiments/2d_tracking_test/README.md`, Round 4b) that a
      tracker can silently swap which label refers to which person right as
      a merge splits back into two, with nothing in the frame-count stats
      revealing it. This is not optional spot-checking — treat it as a
      required step for any clip with a merge event.
- [ ] Only after the above: export to Blender for coach review.

## 9. Open engineering decisions to make before/at the session

These aren't resolved yet — flagging so they don't get missed:

- [ ] **Which 2D tracker to actually use.** Everything validated this session
      (YOLO11-pose beating MediaPipe on two-person accuracy) was tested on
      found footage, never on our own live capture. Options: (a) run stock
      FreeMoCap first as the baseline/dry-run per the original plan, then (b)
      integrate the YOLO-based tracker if stock FreeMoCap underperforms on
      real judo footage the way it did on found footage. Don't assume the
      YOLO result transfers without checking on real capture.
- [ ] Whether to attempt the FreeMoCap Blender addon multi-person path
      (`experiments/multiperson_3d_test/`) for a real two-judoka session, or
      stick with single-person Blender exports for the first pass — the
      addon's multi-person mechanism works but has 3 known open bugs
      (position overlap, inverted rig, broken leg geometry) not yet fixed.
