"""
Per-camera, per-frame reliability mask for the 20-camera 040_grappling2 run.

Problem: with 20 cameras there will almost always be *some* camera with
exactly 2 confident detections at any given frame -- but "exactly 2" doesn't
mean "correctly identified 2." During a merge/re-split (bodies overlap so
much the detector or tracker briefly collapses/duplicates boxes), ByteTrack
can re-attach the wrong previous track ID to the wrong physical body once it
splits back into two. That camera will look fine by count alone but be
silently wrong -- and if it gets picked as the reference camera for cross-
view association (triangulate_multiperson.py picks the first camera with
exactly 2 detections), it can corrupt the global person-identity assignment
for every other camera that frame too.

Fix: a camera is only "reliable" at frame F if its detection count is
exactly 2 for every frame in a window around F (default +/-5 frames, ~0.5s
at 20fps). Any nearby dip to <2 or spike to >2 means something unstable
(merge, spurious extra detection, dropped detection) happened close enough
in time that we shouldn't trust this camera's identity labels right at F,
even if F itself shows a clean 2.

Usage: python3 compute_reliability.py  (writes reliability_mask.json)
"""
import json

WINDOW = 5
NUM_CAMS = 20


def compute_mask_for_camera(frames, window=WINDOW):
    n = len(frames)
    counts = [len(fr) for fr in frames]
    reliable = [False] * n
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        reliable[i] = all(counts[j] == 2 for j in range(lo, hi))
    return reliable


def main():
    masks = {}
    stats = []
    for i in range(1, NUM_CAMS + 1):
        cam = f"cam{i:02d}"
        with open(f"keypoints_{cam}.json") as f:
            data = json.load(f)
        frames = data["frames"]
        mask = compute_mask_for_camera(frames)
        masks[cam] = mask
        n_reliable = sum(mask)
        stats.append((cam, n_reliable, len(frames)))

    with open("reliability_mask.json", "w") as f:
        json.dump(masks, f)

    print(f"{'cam':6} {'reliable':>9} {'total':>6} {'%':>6}")
    for cam, n_rel, n_tot in stats:
        print(f"{cam:6} {n_rel:9} {n_tot:6} {100*n_rel/n_tot:5.1f}%")

    # sanity: how many frames have >=2 reliable cameras (needed to triangulate)?
    n_frames = len(next(iter(masks.values())))
    covered = 0
    for i in range(n_frames):
        n_rel_cams = sum(1 for cam in masks if masks[cam][i])
        if n_rel_cams >= 2:
            covered += 1
    print(f"\nframes with >=2 reliable cameras: {covered}/{n_frames} ({100*covered/n_frames:.1f}%)")


if __name__ == "__main__":
    main()
