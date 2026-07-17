"""
Run track_2person_yolo.py across all 20 cameras with a real concurrency cap
(bash job control via `jobs -r` doesn't reliably limit parallelism in a
non-interactive shell -- confirmed the hard way: it let all 20 launch at
once and dropped free memory to ~140MB). This uses a real OS-level semaphore
via a fixed-size subprocess pool instead.

Usage: .venv/bin/python3 run_all_tracking.py [max_workers]
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

CAMS = [f"cam{i:02d}" for i in range(1, 21)]


def track_one(cam):
    raw = f"tracked_videos/{cam}_tracked_raw.mp4"
    final = f"tracked_videos/{cam}_tracked.mp4"
    stats = f"tracked_videos/{cam}_stats.txt"

    with open(stats, "w") as f:
        r1 = subprocess.run(
            [".venv/bin/python3", "track_2person_yolo.py", f"all20_cams/{cam}_040grappling.mp4", raw],
            stdout=f, stderr=subprocess.STDOUT,
        )
    if r1.returncode != 0:
        return cam, "TRACKING FAILED"

    r2 = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", final],
    )
    if r2.returncode != 0:
        return cam, "ENCODE FAILED"

    subprocess.run(["rm", "-f", raw])
    return cam, "OK"


def main(max_workers=4):
    print(f"tracking {len(CAMS)} cameras with max {max_workers} concurrent")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(track_one, cam): cam for cam in CAMS}
        for fut in as_completed(futures):
            cam, status = fut.result()
            print(f"{cam}: {status}", flush=True)


if __name__ == "__main__":
    max_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    main(max_workers)
