"""
Re-draw a tracked camera's video using the human-verified Bob/John identity
map (identity_map.json) instead of raw, unstable YOLO+ByteTrack track IDs.
Frames/track-IDs not covered by any Bob/John range in the map are drawn
dimmed and labeled "unclear" -- these are exactly the frames that get
excluded from that camera's contribution to triangulation.

Usage: .venv/bin/python3 build_corrected_video.py <cam> <output.mp4>
"""
import json
import sys

import cv2
import numpy as np

SKELETON = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13),
    (6, 7), (6, 8), (7, 9), (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7),
]
PERSON_COLORS = {"Bob": (255, 100, 0), "John": (0, 100, 255)}  # BGR
UNCLEAR_COLOR = (120, 120, 120)


def build_lookup(cam_map):
    """frame_idx -> {track_id: person_name}, plus a separate unclear-range list."""
    lookup = {}
    for person in ("Bob", "John"):
        for rng in cam_map.get(person, []):
            for f in range(rng["start"], rng["end"]):
                lookup.setdefault(f, {})[rng["track_id"]] = person
    return lookup


def run(cam, output_path):
    with open("identity_map.json") as f:
        identity_map = json.load(f)
    if cam not in identity_map:
        raise ValueError(f"no identity map recorded yet for {cam}")
    lookup = build_lookup(identity_map[cam])

    with open(f"keypoints_{cam}.json") as f:
        kp_data = json.load(f)
    frames = kp_data["frames"]

    input_video = f"all20_cams/{cam}_040grappling.mp4"
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_idx >= len(frames):
            break
        dets = frames[frame_idx]
        frame_lookup = lookup.get(frame_idx, {})

        for track_id, joints in dets.items():
            person = frame_lookup.get(track_id)
            color = PERSON_COLORS.get(person, UNCLEAR_COLOR)
            label = person if person else "unclear"

            pts = np.array([[j[0], j[1]] for j in joints])
            for x, y in pts:
                if x > 0 and y > 0:
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1)
            for a, b in SKELETON:
                xa, ya = pts[a - 1]
                xb, yb = pts[b - 1]
                if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                    cv2.line(frame_bgr, (int(xa), int(ya)), (int(xb), int(yb)), color, 2)
            if pts[0][0] > 0:
                cv2.putText(
                    frame_bgr, label, (int(pts[0][0]), int(pts[0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
                )

        bottom_text = f"frame {frame_idx}"
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4
        (text_w, text_h), _ = cv2.getTextSize(bottom_text, font, scale, thickness)
        x = (width - text_w) // 2
        y = height - 30
        cv2.rectangle(frame_bgr, (x - 12, y - text_h - 12), (x + text_w + 12, y + 12), (0, 0, 0), -1)
        cv2.putText(frame_bgr, bottom_text, (x, y), font, scale, (255, 255, 255), thickness)

        writer.write(frame_bgr)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"wrote corrected video to {output_path}")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
