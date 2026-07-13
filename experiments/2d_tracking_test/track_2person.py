"""
Phase 0 spike: can a MediaPipe-family multi-person pose model track two
grappling judoka separately through contact, using a single (found-footage,
monocular) video clip?

This intentionally uses PoseLandmarker in multi-pose mode (num_poses=2), NOT
the legacy single-person mediapipe.solutions.pose that skellytracker wraps by
default -- this is a direct test of the "swap the 2D tracker" fallback option
documented in IMPLEMENTATION_PLAN.md.

Usage: .venv/bin/python track_2person.py <input.mp4> <output_annotated.mp4>
"""
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# BlazePose 33-landmark skeleton connections (mp.solutions.pose isn't available
# in this mediapipe build on Python 3.13, so this is hardcoded from the
# standard BlazePose topology).
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]
PERSON_COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255)]


def run(input_path: str, output_path: str, num_poses: int = 2):
    base_options = mp_python.BaseOptions(model_asset_path="pose_landmarker_full.task")
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detections_per_person = []  # frame -> count of poses found
    frame_idx = 0

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int((frame_idx / fps) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            n_people = len(result.pose_landmarks)
            detections_per_person.append(n_people)

            for person_idx, landmarks in enumerate(result.pose_landmarks):
                color = PERSON_COLORS[person_idx % len(PERSON_COLORS)]
                pts = []
                for lm in landmarks:
                    x, y = int(lm.x * width), int(lm.y * height)
                    pts.append((x, y))
                    cv2.circle(frame_bgr, (x, y), 3, color, -1)
                for a, b in POSE_CONNECTIONS:
                    if a < len(pts) and b < len(pts):
                        cv2.line(frame_bgr, pts[a], pts[b], color, 2)
                if pts:
                    cv2.putText(
                        frame_bgr, f"person {person_idx}", pts[0],
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                    )

            cv2.putText(
                frame_bgr, f"frame {frame_idx} poses={n_people}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )
            writer.write(frame_bgr)
            frame_idx += 1

    cap.release()
    writer.release()

    counts = np.array(detections_per_person)
    print(f"\n--- {input_path} ---")
    print(f"frames processed: {len(counts)} (declared frame_count={frame_count})")
    print(f"frames with 0 people detected: {(counts == 0).sum()}")
    print(f"frames with 1 person detected: {(counts == 1).sum()}")
    print(f"frames with 2 people detected: {(counts == 2).sum()}")
    print(f"frames with >2 detected (likely false positive): {(counts > 2).sum()}")
    print(f"annotated video written to: {output_path}")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
