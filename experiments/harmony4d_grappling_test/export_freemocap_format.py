"""
Convert our custom triangulated 3D output (COCO-17 joints, from
experiments/freemocap_3d_test/triangulate.py) into the exact folder/file
format the ajc27_freemocap_blender_addon expects, so we can drive FreeMoCap's
own rigged-mannequin Blender addon instead of our own stick-figure hack.

Format requirements (verified against the addon's actual source, pip-
installed locally -- see README.md):
  output_data/
    mediapipe_body_3d_xyz.npy               (numFrames, 33, 3) mm
    mediapipe_right_hand_3d_xyz.npy         (numFrames, 21, 3) mm
    mediapipe_left_hand_3d_xyz.npy          (numFrames, 21, 3) mm
    mediapipe_face_3d_xyz.npy               (numFrames, 478, 3) mm
    center_of_mass/mediapipe_total_body_center_of_mass_xyz.npy   (numFrames, 3)
    center_of_mass/mediapipe_segmentCOM_frame_joint_xyz.npy      (existence-checked only)
    raw_data/mediapipe_3dData_numFrames_numTrackedPoints_reprojectionError.npy  (numFrames, 553)

We only tracked 17 COCO-format body joints (no hands/face) with YOLO, so:
  - hands and face are filled with zeros (addon requires the files to exist;
    we have no finger/face tracking data)
  - reprojection error is filled with zeros (addon only requires "not all
    NaN", not accurate values -- we didn't compute per-joint reprojection
    error in triangulate.py)
  - MediaPipe body joints we have no COCO equivalent for (eye corners, mouth,
    fingers on the body array, heel/toe) are approximated: eye
    inner/outer duplicate the single COCO eye point; mouth duplicates nose;
    finger points on the body array (left/right pinky/index/thumb) duplicate
    the wrist; heel/foot_index are offset from the ankle along the raw
    horizontal axis (NOT duplicated exactly onto the ankle -- the addon's
    put_skeleton_on_ground() derives its coordinate frame from cross products
    of heel/foot_index/ankle-adjacent points, which degenerates to NaN if
    those points are identical).

Missing frames/joints (found footage was ~97% coverage) are linearly
interpolated across time per joint per axis before export -- the addon has
no tolerance for gaps.

Usage: python3 export_freemocap_format.py <triangulated_3d.json> <output_recording_folder>
"""
import json
import sys
from pathlib import Path

import numpy as np

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

MEDIAPIPE_BODY_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

HEEL_OFFSET_MM = np.array([-80.0, 0.0, 0.0])   # backward, on the raw horizontal (non-vertical) axis
TOE_OFFSET_MM = np.array([150.0, 0.0, 0.0])    # forward

# MediaPipe's 21-point hand landmark order.
HAND_LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
# (finger direction unit vector in an arbitrary local hand frame, cumulative
# joint distances in mm) -- not real tracked geometry (we have no finger
# tracking at all), just a small, structurally valid, non-degenerate static
# shape so hand bones aren't all zero-length (which crashes BVH export --
# see README.md). fix_hand_data() only *translates* this to the wrist, it
# doesn't rotate it, so the "facing direction" here is arbitrary.
_FINGER_SHAPE = [
    (np.array([1.0, 0.3, 0.0]), [15, 30, 42, 52]),    # thumb
    (np.array([0.8, 1.0, 0.0]), [20, 35, 47, 57]),    # index
    (np.array([0.0, 1.0, 0.0]), [20, 37, 50, 60]),    # middle
    (np.array([-0.8, 1.0, 0.0]), [20, 35, 47, 57]),   # ring
    (np.array([-1.0, 0.3, 0.0]), [18, 30, 40, 48]),   # pinky
]


def build_placeholder_hand(coco_arr, wrist_coco_idx, num_frames, mirror):
    """Static, non-degenerate placeholder hand shape, translated to follow
    the tracked wrist position every frame. Not real finger tracking."""
    hand = np.zeros((num_frames, 21, 3))
    sign = -1.0 if mirror else 1.0
    point_idx = 1
    for direction, distances in _FINGER_SHAPE:
        direction = direction * np.array([sign, 1.0, 1.0])
        unit = direction / np.linalg.norm(direction)
        for dist in distances:
            hand[:, point_idx] = coco_arr[:, wrist_coco_idx] + unit * dist
            point_idx += 1
    hand[:, 0] = coco_arr[:, wrist_coco_idx]  # wrist itself
    return hand


def coco_idx_of(name):
    return COCO_NAMES.index(name)


def load_and_interpolate(json_path):
    with open(json_path) as f:
        data = json.load(f)
    frames = data["frames"]
    num_frames = len(frames)

    arr = np.full((num_frames, len(COCO_NAMES), 3), np.nan)
    for i, frame in enumerate(frames):
        if not frame:  # None or {} -- no camera had 2+ views of this person this frame
            continue
        for j, name in enumerate(COCO_NAMES):
            if name in frame:
                arr[i, j] = frame[name]

    # linear interpolation over frame index per joint per axis, then
    # forward/backward fill any remaining edge NaNs
    for j in range(len(COCO_NAMES)):
        for axis in range(3):
            series = arr[:, j, axis]
            valid = ~np.isnan(series)
            if valid.sum() == 0:
                arr[:, j, axis] = 0.0
                continue
            indices = np.arange(num_frames)
            series[~valid] = np.interp(indices[~valid], indices[valid], series[valid])
            arr[:, j, axis] = series

    return arr


def build_mediapipe_body(coco_arr):
    num_frames = coco_arr.shape[0]
    coco_idx = {name: i for i, name in enumerate(COCO_NAMES)}
    body = np.zeros((num_frames, 33, 3))

    direct_map = {
        "nose": "nose", "left_ear": "left_ear", "right_ear": "right_ear",
        "left_shoulder": "left_shoulder", "right_shoulder": "right_shoulder",
        "left_elbow": "left_elbow", "right_elbow": "right_elbow",
        "left_wrist": "left_wrist", "right_wrist": "right_wrist",
        "left_hip": "left_hip", "right_hip": "right_hip",
        "left_knee": "left_knee", "right_knee": "right_knee",
        "left_ankle": "left_ankle", "right_ankle": "right_ankle",
    }
    # (source coco joint, xyz offset in mm) -- offsets are small and somewhat
    # arbitrary (not anatomically precise), but must be NONZERO and distinct
    # per point: the addon builds bones between these points, and a
    # zero-length bone (two joints at the exact same position) produces a
    # singular pose matrix that crashes BVH export (`Matrix.inverted()`
    # fails). Exact duplicates are what caused that crash on the first run.
    approx_map = {
        "left_eye_inner": ("left_eye", np.array([15.0, 0.0, 0.0])),
        "left_eye": ("left_eye", np.array([0.0, 0.0, 0.0])),
        "left_eye_outer": ("left_eye", np.array([-15.0, 0.0, 0.0])),
        "right_eye_inner": ("right_eye", np.array([-15.0, 0.0, 0.0])),
        "right_eye": ("right_eye", np.array([0.0, 0.0, 0.0])),
        "right_eye_outer": ("right_eye", np.array([15.0, 0.0, 0.0])),
        "mouth_left": ("nose", np.array([-25.0, 40.0, 0.0])),
        "mouth_right": ("nose", np.array([25.0, 40.0, 0.0])),
        "left_pinky": ("left_wrist", np.array([20.0, 0.0, 10.0])),
        "left_index": ("left_wrist", np.array([25.0, 0.0, -5.0])),
        "left_thumb": ("left_wrist", np.array([15.0, 0.0, -15.0])),
        "right_pinky": ("right_wrist", np.array([-20.0, 0.0, 10.0])),
        "right_index": ("right_wrist", np.array([-25.0, 0.0, -5.0])),
        "right_thumb": ("right_wrist", np.array([-15.0, 0.0, -15.0])),
    }

    for mp_idx, mp_name in enumerate(MEDIAPIPE_BODY_NAMES):
        if mp_name in direct_map:
            body[:, mp_idx] = coco_arr[:, coco_idx[direct_map[mp_name]]]
        elif mp_name in approx_map:
            source_name, offset = approx_map[mp_name]
            body[:, mp_idx] = coco_arr[:, coco_idx[source_name]] + offset
        elif mp_name == "left_heel":
            body[:, mp_idx] = coco_arr[:, coco_idx["left_ankle"]] + HEEL_OFFSET_MM
        elif mp_name == "right_heel":
            body[:, mp_idx] = coco_arr[:, coco_idx["right_ankle"]] + HEEL_OFFSET_MM
        elif mp_name == "left_foot_index":
            body[:, mp_idx] = coco_arr[:, coco_idx["left_ankle"]] + TOE_OFFSET_MM
        elif mp_name == "right_foot_index":
            body[:, mp_idx] = coco_arr[:, coco_idx["right_ankle"]] + TOE_OFFSET_MM
        else:
            raise ValueError(f"unhandled mediapipe body joint: {mp_name}")

    return body


def main(json_path, out_folder, input_unit_scale_to_mm=1.0):
    out_folder = Path(out_folder)
    output_data = out_folder / "output_data"
    (output_data / "center_of_mass").mkdir(parents=True, exist_ok=True)
    (output_data / "raw_data").mkdir(parents=True, exist_ok=True)

    coco_arr = load_and_interpolate(json_path) * input_unit_scale_to_mm

    # Harmony4D's calibration convention has Y increasing DOWNWARD (confirmed
    # empirically: nose_Y - ankle_Y is negative in 100% of 497 sampled frames,
    # mean -1.27m -- exactly a plausible head-to-ankle span, whereas the Z-axis
    # comparison was noisy/inconsistent, 85% and high variance). Blender/the
    # FreeMoCap addon expect Z-up. Remap: new_Z = -old_Y (flips the down-
    # pointing axis to point up), new_Y = old_Z, X unchanged. This is a proper
    # 90-degree rotation about X (determinant +1), not a mirror -- it doesn't
    # touch left/right chirality. This was the actual cause of every "one (or
    # both) people render upside-down" result in this experiment folder; the
    # heel/toe-placeholder theory carried over from multiperson_3d_test's CMU
    # Panoptic test was the wrong diagnosis for this dataset.
    coco_arr = coco_arr[..., [0, 2, 1]]
    coco_arr[..., 2] *= -1

    num_frames = coco_arr.shape[0]

    body = build_mediapipe_body(coco_arr)
    np.save(output_data / "mediapipe_body_3d_xyz.npy", body)

    right_hand = build_placeholder_hand(coco_arr, coco_idx_of("right_wrist"), num_frames, mirror=False)
    left_hand = build_placeholder_hand(coco_arr, coco_idx_of("left_wrist"), num_frames, mirror=True)
    face = np.zeros((num_frames, 478, 3))
    np.save(output_data / "mediapipe_right_hand_3d_xyz.npy", right_hand)
    np.save(output_data / "mediapipe_left_hand_3d_xyz.npy", left_hand)
    np.save(output_data / "mediapipe_face_3d_xyz.npy", face)

    total_body_com = body.mean(axis=1)  # crude approximation: mean of all body markers
    np.save(output_data / "center_of_mass" / "mediapipe_total_body_center_of_mass_xyz.npy", total_body_com)
    np.save(output_data / "center_of_mass" / "mediapipe_segmentCOM_frame_joint_xyz.npy", np.zeros((1, 3)))

    reprojection_error = np.zeros((num_frames, 33 + 21 + 21 + 478))
    np.save(output_data / "raw_data" / "mediapipe_3dData_numFrames_numTrackedPoints_reprojectionError.npy", reprojection_error)

    print(f"wrote FreeMoCap-format recording folder at {out_folder}")
    print(f"  body: {body.shape}, frames: {num_frames}")


if __name__ == "__main__":
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    main(sys.argv[1], sys.argv[2], input_unit_scale_to_mm=scale)
