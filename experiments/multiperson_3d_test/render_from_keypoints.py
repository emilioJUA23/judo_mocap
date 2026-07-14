"""
Draw skeleton overlays onto a source video from a (possibly hand-corrected)
keypoints JSON, instead of running live inference. Used to re-render
clip3_soto_makikomi_325_39.mp4 after manually fixing the id-swap in
fix_id_swap.py -- see README.md.

Usage: python3 render_from_keypoints.py <source.mp4> <keypoints.json> <out.mp4>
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
ID_COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255), (255, 255, 0)]


def render(source_path, json_path, output_path):
    with open(json_path) as f:
        data = json.load(f)
    frames_data = data["frames"]

    cap = cv2.VideoCapture(source_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while cap.isOpened() and frame_idx < len(frames_data):
        ok, frame_bgr = cap.read()
        if not ok:
            break

        frame_data = frames_data[frame_idx]
        ids_present = sorted(frame_data.keys(), key=int)
        for track_id, joints in frame_data.items():
            color = ID_COLORS[int(track_id) % len(ID_COLORS)]
            pts = np.array([[x, y] for x, y, conf in joints])
            for (x, y), (_, _, conf) in zip(pts, joints):
                if conf > 0.1:
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1)
            for a, b in SKELETON:
                xa, ya, ca = joints[a - 1]
                xb, yb, cb = joints[b - 1]
                if ca > 0.1 and cb > 0.1:
                    cv2.line(frame_bgr, (int(xa), int(ya)), (int(xb), int(yb)), color, 2)
            if joints[0][2] > 0.1:
                cv2.putText(
                    frame_bgr, f"id {track_id}", (int(joints[0][0]), int(joints[0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                )

        cv2.putText(
            frame_bgr, f"frame {frame_idx} people={len(ids_present)} ids={ids_present}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        writer.write(frame_bgr)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"wrote {output_path}")


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3])
