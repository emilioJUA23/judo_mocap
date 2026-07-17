"""
Triangulate 3D joints using the human-verified Bob/John identity map
(identity_map.json) instead of triangulate_multiperson.py's automatic
reprojection-error-based cross-view association.

Since a human has already told us exactly which raw track ID is which real
person, per camera, per frame range, there's no cross-view association
problem left to solve algorithmically -- we already know ground truth. This
script just:

1. For each camera + frame, look up which track_id (if any) is Bob and
   which is John, per identity_map.json.
2. For each person, gather 2D detections from every camera that has a
   mapped ID for them that frame (cameras with no mapping -- background,
   unclear/entangled, or simply absent -- are skipped for that frame).
3. Triangulate each joint via linear DLT using whichever cameras have data
   (minimum 2), same fisheye-aware undistortion as triangulate_multiperson.py.
4. Same anatomical-plausibility sanity filter as a safety net (should rarely
   trigger now, since identity itself is no longer being guessed).

Usage: python3 triangulate_from_identity_map.py <calibration.json> <out_prefix> \
    cam01=keypoints_cam01.json cam05=keypoints_cam05.json ...
"""
import json
import sys

import cv2
import numpy as np

CONF_THRESHOLD = 0.3
MIN_TORSO_LENGTH_M = 0.25
MAX_TORSO_LENGTH_M = 0.70
JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def load_calibration(calib_path, camera_names):
    with open(calib_path) as f:
        data = json.load(f)
    cams = {}
    for c in data["cameras"]:
        if c["name"] not in camera_names:
            continue
        K = np.array(c["K"], dtype=np.float64)
        dist = np.array(c["distCoef"], dtype=np.float64)
        R = np.array(c["R"], dtype=np.float64)
        t = np.array(c["t"], dtype=np.float64).reshape(3, 1)
        P = K @ np.hstack([R, t])
        cams[c["name"]] = {
            "K": K, "dist": dist, "R": R, "t": t, "P": P,
            "fisheye": c.get("distortion_model") == "fisheye",
        }
    return cams


def undistort_point(x, y, K, dist, fisheye):
    pts = np.array([[[x, y]]], dtype=np.float64)
    if fisheye:
        undistorted = cv2.fisheye.undistortPoints(pts, K, dist.reshape(4, 1), P=K)
    else:
        undistorted = cv2.undistortPoints(pts, K, dist, P=K)
    return undistorted[0, 0]


def triangulate_dlt(points_2d, projection_matrices):
    A = []
    for (u, v), P in zip(points_2d, projection_matrices):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def build_lookup(cam_map):
    """frame_idx -> {track_id: person_name}, per the human-verified ranges."""
    lookup = {}
    for person in ("Bob", "John"):
        for rng in cam_map.get(person, []):
            for f in range(rng["start"], rng["end"]):
                lookup.setdefault(f, {})[rng["track_id"]] = person
    return lookup


def main(calib_path, out_prefix, camera_json_args):
    camera_data = {}
    for arg in camera_json_args:
        cam_key, json_path = arg.split("=", 1)
        with open(json_path) as f:
            camera_data[cam_key] = json.load(f)

    with open("identity_map.json") as f:
        identity_map = json.load(f)

    missing = set(camera_data) - set(identity_map)
    if missing:
        raise ValueError(f"no identity map recorded yet for: {missing}")

    lookups = {cam: build_lookup(identity_map[cam]) for cam in camera_data}
    cams = load_calibration(calib_path, set(camera_data.keys()))
    num_frames = min(d["num_frames"] for d in camera_data.values())

    frames_per_person = {"Bob": [None] * num_frames, "John": [None] * num_frames}
    implausible_frames = {"Bob": 0, "John": 0}
    no_data_frames = {"Bob": 0, "John": 0}

    for frame_idx in range(num_frames):
        for person in ("Bob", "John"):
            points_per_joint = {j: ([], []) for j in JOINT_NAMES}  # joint -> (points_2d, proj_mats)
            for cam_key, data in camera_data.items():
                frame_lookup = lookups[cam_key].get(frame_idx, {})  # {track_id: person_name}
                track_id = next((tid for tid, p in frame_lookup.items() if p == person), None)
                if track_id is None:
                    continue
                fd = data["frames"][frame_idx]
                if track_id not in fd:
                    continue
                joints = fd[track_id]
                cam = cams[cam_key]
                for j_idx, jname in enumerate(JOINT_NAMES):
                    x, y, conf = joints[j_idx]
                    if conf < CONF_THRESHOLD:
                        continue
                    ux, uy = undistort_point(x, y, cam["K"], cam["dist"], cam["fisheye"])
                    points_per_joint[jname][0].append((ux, uy))
                    points_per_joint[jname][1].append(cam["P"])

            joint_positions = {}
            for jname, (pts2d, proj_mats) in points_per_joint.items():
                if len(pts2d) >= 2:
                    joint_positions[jname] = triangulate_dlt(pts2d, proj_mats).tolist()

            if not joint_positions:
                no_data_frames[person] += 1
                continue

            if "left_shoulder" in joint_positions and "left_hip" in joint_positions:
                torso_len = np.linalg.norm(
                    np.array(joint_positions["left_shoulder"]) - np.array(joint_positions["left_hip"])
                )
                if not (MIN_TORSO_LENGTH_M <= torso_len <= MAX_TORSO_LENGTH_M):
                    implausible_frames[person] += 1
                    continue

            frames_per_person[person][frame_idx] = joint_positions

    for i, person in enumerate(("Bob", "John")):
        out_path = f"{out_prefix}_person{i}.json"
        with open(out_path, "w") as f:
            json.dump({"joint_names": JOINT_NAMES, "frames": frames_per_person[person]}, f)
        n_with_data = sum(1 for fr in frames_per_person[person] if fr)
        print(
            f"{person} (person{i}): {n_with_data}/{num_frames} frames with 3D data "
            f"({implausible_frames[person]} rejected as implausible, "
            f"{no_data_frames[person]} had no mapped camera data) -> {out_path}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
