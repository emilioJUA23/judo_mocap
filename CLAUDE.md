# Judo MoCap POC

## Purpose

Proof-of-concept to capture judo training/demonstration video and convert it into
3D animation for post-hoc technique study (coaches and judokas reviewing throws,
entries, kuzushi/off-balancing, groundwork transitions, etc.). We are evaluating
[FreeMoCap](https://github.com/freemocap/freemocap) as the markerless motion
capture engine.

This repo is currently a research/planning workspace, not a shipped product.
See `IMPLEMENTATION_PLAN.md` for the full plan, including physical (non-code)
preparation.

## Repo layout

- `freemocap/` — **vendored upstream clone** of https://github.com/freemocap/freemocap
  (shallow clone, `main` branch, cloned 2026-07-13). Treat as third-party/reference
  code. Do not commit changes to it directly — if we need to patch it, fork it or
  isolate patches so upstream updates (`git pull`) stay clean. Re-clone or `git pull`
  inside `freemocap/` to update; don't hand-edit vendored files.
- `IMPLEMENTATION_PLAN.md` — phased plan covering hardware shopping list, physical
  space/session prep, calibration procedure, software setup, capture protocol,
  processing pipeline, and known risks specific to judo (two-person contact,
  occlusion, throw speed).
- `PHYSICAL_TEST_PREP.md` — action-oriented checklist to work through before the
  first real multi-camera capture session (shopping list, venue/camera setup,
  calibration procedure, session plan, processing QA). Distilled from
  `IMPLEMENTATION_PLAN.md` plus everything learned in `experiments/`.
- `experiments/` — spikes run against found footage / public sample datasets
  (no physical capture yet). Each subfolder has its own README with what was
  tested and what was found; `2d_tracking_test/` in particular has the evidence
  behind most of the two-person tracking risk assessments elsewhere in this repo.
- (future) our own capture/processing scripts, session data, and Blender outputs
  should live outside `freemocap/`, e.g. in `sessions/`, `scripts/`, `blender/` —
  create these as the POC materializes, don't pre-create empty scaffolding.

## What FreeMoCap actually is (so we don't re-derive this every session)

- Multi-camera **markerless** motion capture: N synchronized webcams (2 minimum,
  3-4+ recommended for occlusion robustness) → 2D pose estimation per camera →
  3D triangulation → skeleton → optional Blender export/animation.
- Key components (installed as pinned dependencies in `freemocap/pyproject.toml`):
  - `skellycam` — multi-camera capture & hardware sync
  - `skellytracker` (wraps MediaPipe, and other trackers) — 2D pose/keypoint tracking
  - `aniposelib` — camera calibration (Charuco board) + 3D triangulation
  - `skellyforge` — post-processing (filtering/smoothing) of 3D skeleton data
  - `ajc27_freemocap_blender_addon` — imports the output skeleton/animation into Blender
  - `skelly_viewer` — quick 3D playback viewer
- Requires Python 3.10–3.12 (3.12 recommended), pip-installable (`pip install freemocap`)
  or run from source (`pip install -e .` inside `freemocap/`) with a GUI entry point
  (`freemocap` / `python -m freemocap`).
- Calibration workflow: record a short video of a Charuco board moved through the
  shared capture volume with all cameras simultaneously, then process it to compute
  camera intrinsics/extrinsics for that session. **Calibration must be redone any time
  a camera is moved.**
- License: AGPLv3 — if we ever build a product on top of this rather than just an
  internal POC, revisit licensing implications (AGPL requires derivative works that
  are network-accessible to also be source-available, or we license commercially
  from the maintainers).

## Open risk we have NOT yet validated (verify early, before buying hardware)

FreeMoCap's pipeline (MediaPipe-based 2D tracking) was designed and is best
documented for **single-subject** capture. Judo is inherently **two people in
constant physical contact and mutual occlusion** (grips, throws, groundwork), which
is a much harder case than the solo-movement scenarios FreeMoCap is usually shown
solving. Whether it tracks two overlapping/grappling bodies reliably — and whether
it can even distinguish/assign two skeletons — is unconfirmed from the code alone.
**This should be the very first thing we test (Phase 0 in the implementation plan)
before committing to camera/venue purchases.**

## Working conventions for this repo

- Keep `freemocap/` pristine/upstream — all our own code, configs, and notes live
  at the top level or in sibling folders.
- When referencing FreeMoCap internals, cite the actual file path under `freemocap/`
  rather than relying on general knowledge of the project, since pinned sub-package
  versions (`skellytracker`, `skellycam`, etc.) may differ from what's in this clone.
- This is a POC: prefer the smallest test that answers a risk question (see Phase 0)
  over building out infrastructure speculatively.
