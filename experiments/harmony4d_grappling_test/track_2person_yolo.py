"""
Phase 0 spike, take 2: YOLO11-pose (top-down, detection-first) multi-person
tracking on the same footage that MediaPipe's bottom-up PoseLandmarker failed
on (see README.md). Top-down models find each person's bounding box first via
object detection, then run pose estimation per box independently -- the
hypothesis is this disambiguates overlapping/grappling people better than
MediaPipe's part-association approach, which produced fused "chimera"
skeletons.

Uses Ultralytics' built-in .track() (ByteTrack) so we also get an identity ID
per person across frames, letting us check ID stability (does uke stay ID 1
the whole clip, or does tracking swap/reassign identities through contact?)
in addition to raw per-frame detection counts.

Usage: .venv/bin/python track_2person_yolo.py <input.mp4> <output_annotated.mp4>
"""
import sys
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

SKELETON = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13),
    (6, 7), (6, 8), (7, 9), (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7),
]
ID_COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255), (255, 255, 0)]


def run(input_path: str, output_path: str, model_name: str = "yolo11x-pose.pt"):
    model = YOLO(model_name)

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detections_per_frame = []
    ids_seen_per_frame = []
    frame_idx = 0

    cap.release()
    results = model.track(
        source=input_path,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.3,
        verbose=False,
        stream=True,
    )

    cap = cv2.VideoCapture(input_path)
    for result in results:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        n_people = len(result.boxes) if result.boxes is not None else 0
        detections_per_frame.append(n_people)

        frame_ids = []
        if result.boxes is not None and result.boxes.id is not None:
            frame_ids = [int(i) for i in result.boxes.id.tolist()]
        ids_seen_per_frame.append(frame_ids)

        if result.keypoints is not None:
            kpts_xy = result.keypoints.xy.cpu().numpy()  # (N, 17, 2)
            for person_idx in range(kpts_xy.shape[0]):
                track_id = frame_ids[person_idx] if person_idx < len(frame_ids) else person_idx
                color = ID_COLORS[track_id % len(ID_COLORS)]
                pts = kpts_xy[person_idx]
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
                        frame_bgr, f"id {track_id}", (int(pts[0][0]), int(pts[0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                    )

        cv2.putText(
            frame_bgr, f"frame {frame_idx} people={n_people} ids={frame_ids}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

        # Large frame counter at the bottom, for calling out specific frames
        # (e.g. "id swap at frame 396") during human review.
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

    counts = np.array(detections_per_frame)
    all_ids = set()
    for ids in ids_seen_per_frame:
        all_ids.update(ids)

    print(f"\n--- {input_path} ({model_name}) ---")
    print(f"frames processed: {len(counts)}")
    print(f"frames with 0 people detected: {(counts == 0).sum()}")
    print(f"frames with 1 person detected: {(counts == 1).sum()}")
    print(f"frames with 2 people detected: {(counts == 2).sum()}")
    print(f"frames with >2 detected (likely false positive): {(counts > 2).sum()}")
    print(f"distinct track IDs seen across whole clip: {sorted(all_ids)}")
    print(f"  (ideally exactly 2 stable IDs; more IDs = identity switches during contact)")
    print(f"annotated video written to: {output_path}")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
