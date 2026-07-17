"""
Build a per-sequence calibration file from Harmony4D's FiftyOne sample
metadata (harmony4d_samples.json -- pulled directly from the dataset's
samples.json on Hugging Face, no FiftyOne/mongo install needed).

IMPORTANT: Harmony4D's camera_intrinsics gives exactly 4 distortion
coefficients (k1, k2, k3, k4). That is OpenCV's FISHEYE model signature, not
the standard 5-param Brown-Conrady model CMU Panoptic used in
multiperson_3d_test/calibration_160422_ultimatum1.json (5 coeffs:
k1,k2,p1,p2,k3). Loading these with cv2.undistortPoints (the standard model)
would silently misundistort every point -- GoPro wide/superview lenses are
genuinely fisheye. This file tags "distortion_model": "fisheye" so the
triangulation script picks the right cv2.fisheye.* calls.

Usage: python3 build_calibration.py <sequence_name> <out.json> cam01 cam10 cam14 cam20
"""
import json
import sys


def main(sequence_name, out_path, camera_names):
    with open("harmony4d_samples.json") as f:
        data = json.load(f)

    by_cam = {
        s["camera_name"]: s
        for s in data["samples"]
        if s.get("sequence_name") == sequence_name and s.get("camera_name") in camera_names
    }
    missing = set(camera_names) - set(by_cam)
    if missing:
        raise ValueError(f"cameras not found for {sequence_name}: {missing}")

    cameras = []
    for cam_name in camera_names:
        s = by_cam[cam_name]
        intr = s["camera_intrinsics"]
        extr = s["camera_extrinsics"]
        K = [
            [intr["fx"], 0, intr["cx"]],
            [0, intr["fy"], intr["cy"]],
            [0, 0, 1],
        ]
        dist = [intr["k1"], intr["k2"], intr["k3"], intr["k4"]]
        cameras.append(
            {
                "name": cam_name,
                "type": "fisheye",
                "resolution": [intr["width"], intr["height"]],
                "K": K,
                "distCoef": dist,
                "distortion_model": "fisheye",
                "R": extr["R"],
                "t": [[v] for v in extr["t"]],
            }
        )

    with open(out_path, "w") as f:
        json.dump({"calibDataSource": f"harmony4d_{sequence_name}", "cameras": cameras}, f, indent=2)

    print(f"wrote calibration for {len(cameras)} cameras to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
