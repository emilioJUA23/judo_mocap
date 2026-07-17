"""
Cross-view person association + 3D triangulation for a Harmony4D grappling
clip (4 real hardware-synced, calibrated GoPro cameras).

Adapted from experiments/multiperson_3d_test/triangulate_multiperson.py (CMU
Panoptic, 3 cameras). Two real differences from that version:

1. Harmony4D's calibration gives a 4-coefficient (k1,k2,k3,k4) fisheye
   distortion model (GoPro wide lenses), not CMU Panoptic's 5-coefficient
   standard/Brown-Conrady model -- undistortion here uses
   cv2.fisheye.undistortPoints, not cv2.undistortPoints. Using the wrong one
   would silently misundistort every 2D point before triangulation.
2. 4 cameras instead of 3, and calibration camera names are used directly
   ("cam01") rather than remapped through CMU's "00_NN" panel/node scheme.

Method (unchanged from the 3-camera version):
1. Pick a reference camera per frame: whichever camera has exactly 2
   confident detections that frame (first choice by a fixed priority order).
2. Assign the reference camera's 2 detections to global person slots 0/1
   using 3D position continuity frame-to-frame (not camera-local track IDs).
3. For every other camera's detections, decide which global person via
   whichever pairing gives the lower combined reprojection error against the
   reference camera.
4. Triangulate each joint per person via linear DLT using every camera with
   a confident detection for that person.

Usage: python3 triangulate_multiperson.py <calibration.json> <out_prefix> \
    cam01=keypoints_cam01.json cam10=keypoints_cam10.json ... \
    [--reliability reliability_mask.json]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CONF_THRESHOLD = 0.3
MAX_REPROJECTION_ERROR = 100.0
# Sanity band for shoulder-to-hip torso length, in meters (real humans are
# ~0.4-0.55m; generous band to tolerate bent-over grappling poses). This
# room has a calibration mannequin + camera-operator equipment along the
# wall that YOLO occasionally false-positives as a "person" -- cam10/cam14/
# cam20 detect 3-6 people per frame instead of 2 (cam01 stays clean). The
# MAX_REPROJECTION_ERROR check above doesn't always catch a real-person /
# false-positive pairing (can still look geometrically consistent from two
# viewpoints), so this catches what slips through: same class of bug as the
# "crew member through an open door" case in multiperson_3d_test/README.md,
# same fix -- reject the implausible frame rather than trust the pairing.
MIN_TORSO_LENGTH_M = 0.25
MAX_TORSO_LENGTH_M = 0.70
TORSO_JOINTS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
JOINT_IDX = {name: i for i, name in enumerate(JOINT_NAMES)}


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
            "K": K,
            "dist": dist,
            "R": R,
            "t": t,
            "P": P,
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


def reproject(point_3d, cam):
    point_h = np.append(point_3d, 1.0)
    proj = cam["P"] @ point_h
    return proj[:2] / proj[2]


def torso_point(joints):
    pts = []
    for name in TORSO_JOINTS:
        x, y, conf = joints[JOINT_IDX[name]]
        if conf >= CONF_THRESHOLD:
            pts.append((x, y))
    if not pts:
        return None
    return np.mean(pts, axis=0)


def reprojection_error_for_pairing(det_a, cam_a, det_b, cam_b):
    ta = torso_point(det_a)
    tb = torso_point(det_b)
    if ta is None or tb is None:
        return None
    ua, va = undistort_point(ta[0], ta[1], cam_a["K"], cam_a["dist"], cam_a["fisheye"])
    ub, vb = undistort_point(tb[0], tb[1], cam_b["K"], cam_b["dist"], cam_b["fisheye"])
    point_3d = triangulate_dlt([(ua, va), (ub, vb)], [cam_a["P"], cam_b["P"]])
    reproj_a = reproject(point_3d, cam_a)
    reproj_b = reproject(point_3d, cam_b)
    err_a = np.linalg.norm(reproj_a - ta)
    err_b = np.linalg.norm(reproj_b - tb)
    return err_a + err_b, point_3d


def main(calib_path, out_prefix, camera_json_args, reliability_mask_path=None):
    camera_data = {}
    for arg in camera_json_args:
        cam_key, json_path = arg.split("=", 1)
        with open(json_path) as f:
            camera_data[cam_key] = json.load(f)

    reliability = None
    if reliability_mask_path:
        with open(reliability_mask_path) as f:
            reliability = json.load(f)
        print(f"loaded reliability mask from {reliability_mask_path}")

    cams = load_calibration(calib_path, set(camera_data.keys()))

    reference_priority = list(camera_data.keys())
    num_frames = min(d["num_frames"] for d in camera_data.values())

    last_known_3d = {0: None, 1: None}
    frames_per_person = {0: [None] * num_frames, 1: [None] * num_frames}
    skipped_frames = 0
    implausible_frames = {0: 0, 1: 0}

    for frame_idx in range(num_frames):
        frame_dets = {}
        for cam_key, data in camera_data.items():
            if reliability is not None and not reliability.get(cam_key, [True] * num_frames)[frame_idx]:
                frame_dets[cam_key] = {}  # treat as no data: this camera's tracking is unstable nearby
                continue
            fd = data["frames"][frame_idx]
            frame_dets[cam_key] = {tid: joints for tid, joints in fd.items()}

        ref_cam_key = None
        for candidate in reference_priority:
            if len(frame_dets[candidate]) == 2:
                ref_cam_key = candidate
                break
        if ref_cam_key is None:
            skipped_frames += 1
            continue

        ref_cam = cams[ref_cam_key]
        ref_dets = list(frame_dets[ref_cam_key].items())

        if last_known_3d[0] is None and last_known_3d[1] is None:
            global_assignment = {ref_dets[0][0]: 0, ref_dets[1][0]: 1}
        else:
            projected = {}
            for g in (0, 1):
                if last_known_3d[g] is not None:
                    projected[g] = reproject(last_known_3d[g], ref_cam)
            costs = np.zeros((2, 2))
            for i, (tid, joints) in enumerate(ref_dets):
                tp = torso_point(joints)
                for g in (0, 1):
                    if tp is None or g not in projected:
                        costs[i, g] = 1e9
                    else:
                        costs[i, g] = np.linalg.norm(tp - projected[g])
            if costs[0, 0] + costs[1, 1] <= costs[0, 1] + costs[1, 0]:
                global_assignment = {ref_dets[0][0]: 0, ref_dets[1][0]: 1}
            else:
                global_assignment = {ref_dets[0][0]: 1, ref_dets[1][0]: 0}

        per_person_camera_joints = {0: {}, 1: {}}
        for tid, joints in ref_dets:
            per_person_camera_joints[global_assignment[tid]][ref_cam_key] = joints

        for cam_key in camera_data:
            if cam_key == ref_cam_key:
                continue
            this_cam = cams[cam_key]
            this_dets = list(frame_dets[cam_key].items())
            if not this_dets:
                continue

            for tid, joints in this_dets:
                best_g, best_err = None, None
                for g in (0, 1):
                    if ref_cam_key not in per_person_camera_joints[g]:
                        continue
                    ref_joints = per_person_camera_joints[g][ref_cam_key]
                    result = reprojection_error_for_pairing(
                        ref_joints, ref_cam, joints, this_cam
                    )
                    if result is None:
                        continue
                    err, _ = result
                    if best_err is None or err < best_err:
                        best_err, best_g = err, g
                if best_g is not None and best_err <= MAX_REPROJECTION_ERROR:
                    per_person_camera_joints[best_g][cam_key] = joints

        for g in (0, 1):
            cam_joints = per_person_camera_joints[g]
            if len(cam_joints) < 2:
                continue
            joint_positions = {}
            for j_idx, jname in enumerate(JOINT_NAMES):
                points_2d, proj_mats = [], []
                for cam_key, joints in cam_joints.items():
                    x, y, conf = joints[j_idx]
                    if conf < CONF_THRESHOLD:
                        continue
                    cam = cams[cam_key]
                    ux, uy = undistort_point(x, y, cam["K"], cam["dist"], cam["fisheye"])
                    points_2d.append((ux, uy))
                    proj_mats.append(cam["P"])
                if len(points_2d) >= 2:
                    joint_positions[jname] = triangulate_dlt(points_2d, proj_mats).tolist()

            if "left_shoulder" in joint_positions and "left_hip" in joint_positions:
                torso_len = np.linalg.norm(
                    np.array(joint_positions["left_shoulder"]) - np.array(joint_positions["left_hip"])
                )
                if not (MIN_TORSO_LENGTH_M <= torso_len <= MAX_TORSO_LENGTH_M):
                    implausible_frames[g] += 1
                    continue  # leave frames_per_person[g][frame_idx] as None

            frames_per_person[g][frame_idx] = joint_positions
            if TORSO_JOINTS[0] in joint_positions:
                pts3d = [joint_positions[n] for n in TORSO_JOINTS if n in joint_positions]
                if pts3d:
                    last_known_3d[g] = np.mean(pts3d, axis=0)

    for g in (0, 1):
        out_path = f"{out_prefix}_person{g}.json"
        with open(out_path, "w") as f:
            json.dump({"joint_names": JOINT_NAMES, "frames": frames_per_person[g]}, f)
        n_with_data = sum(1 for fr in frames_per_person[g] if fr)
        print(
            f"person {g}: {n_with_data}/{num_frames} frames with 3D data "
            f"({implausible_frames[g]} rejected as anatomically implausible) -> {out_path}"
        )

    print(f"skipped {skipped_frames}/{num_frames} frames (no camera had 2 simultaneous detections)")


if __name__ == "__main__":
    args = sys.argv[3:]
    reliability_path = None
    if "--reliability" in args:
        idx = args.index("--reliability")
        reliability_path = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    main(sys.argv[1], sys.argv[2], args, reliability_mask_path=reliability_path)
