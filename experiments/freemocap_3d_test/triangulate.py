"""
Triangulate real 3D joint positions from 2D keypoints detected independently
in each of FreeMoCap's 3 synchronized, calibrated sample cameras.

Unlike the judo experiments (found footage, no calibration, not
synchronized), this sample dataset has genuine camera intrinsics/extrinsics
(freemocap_sample_data_camera_calibration.toml) from an actual Charuco-board
calibration, and the 3 videos are frame-synchronized -- so this is a valid
multi-view triangulation, not the flat/depth-less trick used before.

Method: standard linear (DLT) triangulation via SVD, using every camera that
has a confident detection for a given joint in a given frame (2 or 3 views).
2D points are undistorted using each camera's own distortion coefficients
before triangulating.

Usage: python3 triangulate.py <calibration.toml> <out.json> \
    Cam1=keypoints_Cam1.json Cam2=keypoints_Cam2.json Cam3=keypoints_Cam3.json
"""
import json
import sys

import cv2
import numpy as np
import tomllib

CONF_THRESHOLD = 0.3


def load_calibration(toml_path):
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    cams = {}
    for key, cam in data.items():
        if not key.startswith("cam_"):
            continue
        name = cam["name"]
        K = np.array(cam["matrix"], dtype=np.float64)
        dist = np.array(cam["distortions"], dtype=np.float64)
        rvec = np.array(cam["rotation"], dtype=np.float64)
        tvec = np.array(cam["translation"], dtype=np.float64).reshape(3, 1)
        R, _ = cv2.Rodrigues(rvec)
        P = K @ np.hstack([R, tvec])
        cams[name] = {"K": K, "dist": dist, "P": P}
    return cams


def undistort_point(x, y, K, dist):
    pts = np.array([[[x, y]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pts, K, dist, P=K)
    return undistorted[0, 0]


def triangulate_dlt(points_2d, projection_matrices):
    """points_2d: list of (u, v); projection_matrices: matching list of 3x4 P."""
    A = []
    for (u, v), P in zip(points_2d, projection_matrices):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def main(toml_path, out_path, camera_json_args):
    cams = load_calibration(toml_path)

    camera_data = {}
    for arg in camera_json_args:
        cam_key, json_path = arg.split("=", 1)
        with open(json_path) as f:
            camera_data[cam_key] = json.load(f)

    joint_names = next(iter(camera_data.values()))["keypoint_names"]
    num_frames = min(d["num_frames"] for d in camera_data.values())

    frames_3d = []
    for frame_idx in range(num_frames):
        frame_result = {}
        for j_idx, jname in enumerate(joint_names):
            points_2d = []
            proj_mats = []
            for cam_key, data in camera_data.items():
                frame_data = data["frames"][frame_idx]
                if not frame_data:
                    continue
                # single person recording: take whichever track id is present
                joints = next(iter(frame_data.values()))
                x, y, conf = joints[j_idx]
                if conf < CONF_THRESHOLD:
                    continue
                cam_name = [
                    name for name in cams if cam_key in name
                ]
                if not cam_name:
                    continue
                cam = cams[cam_name[0]]
                ux, uy = undistort_point(x, y, cam["K"], cam["dist"])
                points_2d.append((ux, uy))
                proj_mats.append(cam["P"])

            if len(points_2d) >= 2:
                xyz = triangulate_dlt(points_2d, proj_mats)
                frame_result[jname] = xyz.tolist()
        frames_3d.append(frame_result)

    with open(out_path, "w") as f:
        json.dump({"joint_names": joint_names, "frames": frames_3d}, f)

    n_with_data = sum(1 for f in frames_3d if f)
    print(f"triangulated {n_with_data}/{num_frames} frames with at least some 3D joints")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
