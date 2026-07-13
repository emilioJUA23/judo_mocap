"""
Export raw per-frame, per-person 2D keypoints (YOLO11-pose + ByteTrack) to JSON,
for feeding into a downstream visualization (e.g. Blender). See README.md's
"Sending 2D results to Blender" section for the important caveat: this is
monocular 2D data (x, y pixels only, no depth) -- a flat/depth-less
visualization, not a real 3D reconstruction.

Usage: .venv/bin/python export_keypoints.py <input.mp4> <output.json>
"""
import json
import sys

from ultralytics import YOLO


def run(input_path: str, output_path: str, model_name: str = "yolo11x-pose.pt"):
    model = YOLO(model_name)

    results = model.track(
        source=input_path,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.3,
        verbose=False,
        stream=True,
    )

    frames = []
    for result in results:
        frame_data = {}
        if result.boxes is not None and result.boxes.id is not None and result.keypoints is not None:
            ids = [int(i) for i in result.boxes.id.tolist()]
            kpts_xy = result.keypoints.xy.cpu().numpy()
            kpts_conf = result.keypoints.conf.cpu().numpy()
            for person_idx, track_id in enumerate(ids):
                joints = []
                for j in range(kpts_xy.shape[1]):
                    x, y = kpts_xy[person_idx, j]
                    conf = float(kpts_conf[person_idx, j])
                    joints.append([float(x), float(y), conf])
                frame_data[str(track_id)] = joints
        frames.append(frame_data)

    width = int(result.orig_shape[1]) if hasattr(result, "orig_shape") else None
    height = int(result.orig_shape[0]) if hasattr(result, "orig_shape") else None

    with open(output_path, "w") as f:
        json.dump(
            {
                "source": input_path,
                "num_frames": len(frames),
                "image_width": width,
                "image_height": height,
                "keypoint_names": [
                    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
                    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                    "left_wrist", "right_wrist", "left_hip", "right_hip",
                    "left_knee", "right_knee", "left_ankle", "right_ankle",
                ],
                "frames": frames,
            },
            f,
        )

    print(f"wrote {len(frames)} frames to {output_path}")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
