"""
Cross-view person association + 3D triangulation for the 2-person
ultimatum1 clip (3 real synchronized/calibrated cameras).

New problem vs. the single-person freemocap_3d_test/triangulate.py: each
camera's YOLO+ByteTrack IDs are LOCAL to that camera -- "track 1" in camera
13 has no relationship to "track 1" in camera 24. Before we can triangulate
per-person 3D positions, we have to figure out which detection in each
camera corresponds to which physical person, per frame.

Method:
1. Pick a reference camera per frame: whichever of the 3 cameras has exactly
   2 confident detections that frame (first choice by a fixed priority
   order). Frames where no camera has 2 simultaneous detections are skipped
   -- not enough information to safely disambiguate.
2. Assign the reference camera's 2 detections to global person slots 0/1
   consistently ACROSS frames using position continuity, not camera-local
   track IDs (which we already know can silently switch -- see
   2d_tracking_test/README.md's Round 4b): reproject each global person's
   last known 3D torso position into the current reference camera and match
   to the nearest detection. First frame with 2 detections seeds the
   assignment arbitrarily.
3. For every other camera with a detection that frame, decide which global
   person it belongs to by testing both possible assignments and picking
   whichever gives the LOWER reprojection error when triangulating a
   representative torso point using [reference_camera + this_camera]. This
   is the actual cross-view association step -- geometric consistency, not
   appearance matching.
4. Once every camera's detections are labeled by global person for the
   frame, triangulate each of the 17 joints per person via linear DLT using
   every camera with a confident detection for that person.

Usage: python3 triangulate_multiperson.py <calibration.json> <out_prefix> \
    cam13=keypoints_cam13.json cam24=keypoints_cam24.json cam25=keypoints_cam25.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CONF_THRESHOLD = 0.3
# Max combined (both cameras) reprojection error, in pixels, to accept a
# cross-view pairing as "the same physical person." Without this, a real
# but unrelated third person visible in the shot (confirmed case: a crew
# member visible through an open door in the dome wall, frames 364-374 of
# this clip) gets force-matched to whichever of our 2 tracked people fits
# "best" even when that fit is bad -- there was no way to say "matches
# neither." A genuine same-person match in this data was ~10-30px; the
# background-person case measured ~610px apart in a single camera alone.
MAX_REPROJECTION_ERROR = 100.0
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
        cams[c["name"]] = {"K": K, "dist": dist, "R": R, "t": t, "P": P}
    return cams


def undistort_point(x, y, K, dist):
    pts = np.array([[[x, y]]], dtype=np.float64)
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
    """Triangulate torso point from (det_a in cam_a) + (det_b in cam_b),
    return total reprojection error back into both cameras."""
    ta = torso_point(det_a)
    tb = torso_point(det_b)
    if ta is None or tb is None:
        return None
    ua, va = undistort_point(ta[0], ta[1], cam_a["K"], cam_a["dist"])
    ub, vb = undistort_point(tb[0], tb[1], cam_b["K"], cam_b["dist"])
    point_3d = triangulate_dlt([(ua, va), (ub, vb)], [cam_a["P"], cam_b["P"]])
    reproj_a = reproject(point_3d, cam_a)
    reproj_b = reproject(point_3d, cam_b)
    err_a = np.linalg.norm(reproj_a - ta)
    err_b = np.linalg.norm(reproj_b - tb)
    return err_a + err_b, point_3d


def main(calib_path, out_prefix, camera_json_args):
    camera_data = {}
    for arg in camera_json_args:
        cam_key, json_path = arg.split("=", 1)
        with open(json_path) as f:
            camera_data[cam_key] = json.load(f)

    # camera_key (e.g. "cam13") -> calibration camera name (e.g. "00_13")
    cam_calib_name = {key: f"00_{key.replace('cam', '')}" for key in camera_data}
    cams = load_calibration(calib_path, set(cam_calib_name.values()))

    reference_priority = list(camera_data.keys())
    num_frames = min(d["num_frames"] for d in camera_data.values())

    last_known_3d = {0: None, 1: None}  # global person -> last torso 3D position
    frames_per_person = {0: [None] * num_frames, 1: [None] * num_frames}
    skipped_frames = 0
    reference_switches = []

    for frame_idx in range(num_frames):
        frame_dets = {}  # cam_key -> {local_track_id: joints}
        for cam_key, data in camera_data.items():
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

        ref_cam = cams[cam_calib_name[ref_cam_key]]
        ref_dets = list(frame_dets[ref_cam_key].items())  # [(track_id, joints), ...]

        # Assign reference camera's 2 detections to global person 0/1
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

        per_person_camera_joints = {0: {}, 1: {}}  # global person -> cam_key -> joints
        for tid, joints in ref_dets:
            per_person_camera_joints[global_assignment[tid]][ref_cam_key] = joints

        # For every OTHER camera's detections, decide global person via
        # reprojection-error-minimizing pairing against the reference camera.
        for cam_key in camera_data:
            if cam_key == ref_cam_key:
                continue
            this_cam = cams[cam_calib_name[cam_key]]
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

        # Triangulate each joint per person using all cameras with data.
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
                    cam = cams[cam_calib_name[cam_key]]
                    ux, uy = undistort_point(x, y, cam["K"], cam["dist"])
                    points_2d.append((ux, uy))
                    proj_mats.append(cam["P"])
                if len(points_2d) >= 2:
                    joint_positions[jname] = triangulate_dlt(points_2d, proj_mats).tolist()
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
        print(f"person {g}: {n_with_data}/{num_frames} frames with 3D data -> {out_path}")

    print(f"skipped {skipped_frames}/{num_frames} frames (no camera had 2 simultaneous detections)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
