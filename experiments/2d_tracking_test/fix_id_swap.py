"""
Manual correction for a specific ByteTrack identity swap observed in
clip3_soto_makikomi_325_39.mp4 (see README.md "Round 4 correction").

Around frame 99, the two judoka become a single merged detection for several
frames (85-98, only one box/ID present), then split back into two. When they
split, the label "3" jumped to a fresh detection ~70px from its own previous
position in one frame, while a reactivated "1" picked up the smooth
continuation of the pre-merge trajectory -- i.e. the numeric labels swapped
which physical person they referred to, verified against the source video
(not just inferred from position data).

True identity, confirmed against the footage:
  - old id 1 (frames 0-99)                    -> person "1"
  - old id 3, for frames < 101 (frames 27-100) -> person "2"
  - old id 3, for frames >= 101 (frames 101-121) -> person "1"
  - old id 2 (frame 24 only)                   -> person "2"
  - old id 7 (frames 101-161)                  -> person "2"

This is a one-off, hand-verified fix for this specific clip's specific swap
-- not a general algorithm. A real pipeline would need actual re-ID (e.g.
appearance embeddings) to catch this automatically; ByteTrack here only uses
motion/IOU, which is exactly why it's fooled by a full-occlusion merge+split.

Usage: python3 fix_id_swap.py <in.json> <out.json>
"""
import json
import sys

SWAP_FRAME = 101


def remap(frame_idx, old_id):
    if old_id == "1":
        return "1"
    if old_id == "2":
        return "2"
    if old_id == "3":
        return "2" if frame_idx < SWAP_FRAME else "1"
    if old_id == "7":
        return "2"
    raise ValueError(f"unexpected track id {old_id!r} -- this script is specific to one clip")


def fix(in_path, out_path):
    with open(in_path) as f:
        data = json.load(f)

    new_frames = []
    for i, frame in enumerate(data["frames"]):
        new_frame = {}
        for old_id, joints in frame.items():
            new_frame[remap(i, old_id)] = joints
        new_frames.append(new_frame)

    data["frames"] = new_frames
    with open(out_path, "w") as f:
        json.dump(data, f)

    print(f"wrote corrected keypoints to {out_path}")


if __name__ == "__main__":
    fix(sys.argv[1], sys.argv[2])
