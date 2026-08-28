"""
Shared feature extraction for the meme-mapper project.

We use MediaPipe Holistic to get pose, both hands, and face landmarks in a
single pass. Raw landmarks are:
  - normalized (translated + scaled) so it doesn't matter where you stand
    or how close you are to the camera
  - flattened into one fixed-length numpy vector per frame

The same function is used during data collection, training, and live
inference, so the feature vector is always consistent.
"""

import numpy as np

# Indices into MediaPipe's 468-point face mesh we care about for simple
# expression features (mouth, eyebrows, eyes). These are stable landmark
# IDs from the MediaPipe Face Mesh topology.
FACE_IDX = {
    "mouth_top": 13,
    "mouth_bottom": 14,
    "mouth_left": 61,
    "mouth_right": 291,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_top": 386,
    "right_eye_bottom": 374,
    "left_eyebrow": 105,
    "left_eye_ref": 33,
    "right_eyebrow": 334,
    "right_eye_ref": 263,
}

N_POSE = 33
N_HAND = 21


def _landmarks_to_array(landmark_list, n_points, with_visibility=False):
    """Convert a MediaPipe landmark_list into a flat numpy array, or zeros
    if not detected in this frame."""
    dims = 4 if with_visibility else 3
    if landmark_list is None:
        return np.zeros(n_points * dims, dtype=np.float32)
    pts = []
    for lm in landmark_list.landmark:
        if with_visibility:
            pts.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            pts.extend([lm.x, lm.y, lm.z])
    return np.array(pts, dtype=np.float32)


def _normalize_body_points(flat, n_points, dims, center, scale):
    """Translate by `center` (x,y) and scale by `scale` in-place on a flat
    (n_points*dims,) array. Leaves z / visibility untouched in scale terms
    besides the same divisor, which is fine for our purposes."""
    if scale <= 1e-6:
        return flat
    arr = flat.reshape(n_points, dims).copy()
    arr[:, 0] = (arr[:, 0] - center[0]) / scale
    arr[:, 1] = (arr[:, 1] - center[1]) / scale
    return arr.flatten()


def _dist(a, b):
    return float(np.hypot(a.x - b.x, a.y - b.y))


def _face_features(face_landmarks):
    """Return a small set of normalized expression features instead of
    raw 468 points, so the classifier isn't drowned in noisy face data."""
    if face_landmarks is None:
        return np.zeros(6, dtype=np.float32)

    lm = face_landmarks.landmark
    f = FACE_IDX

    # face width reference for scale-invariance
    face_width = _dist(lm[f["mouth_left"]], lm[f["mouth_right"]]) + 1e-6

    mouth_open = _dist(lm[f["mouth_top"]], lm[f["mouth_bottom"]]) / face_width
    smile_width = _dist(lm[f["mouth_left"]], lm[f["mouth_right"]]) / face_width
    left_eye_open = _dist(lm[f["left_eye_top"]], lm[f["left_eye_bottom"]]) / face_width
    right_eye_open = _dist(lm[f["right_eye_top"]], lm[f["right_eye_bottom"]]) / face_width
    left_brow_raise = _dist(lm[f["left_eyebrow"]], lm[f["left_eye_ref"]]) / face_width
    right_brow_raise = _dist(lm[f["right_eyebrow"]], lm[f["right_eye_ref"]]) / face_width

    return np.array(
        [mouth_open, smile_width, left_eye_open, right_eye_open,
         left_brow_raise, right_brow_raise],
        dtype=np.float32,
    )


def extract_features(results):
    """
    results: the object returned by mediapipe holistic.process(frame)

    Returns a fixed-length 1D numpy feature vector combining:
      - pose landmarks (normalized, with visibility)  -> 33 * 4
      - left hand landmarks (normalized)               -> 21 * 3
      - right hand landmarks (normalized)               -> 21 * 3
      - face expression features                        -> 6
    """
    pose_flat = _landmarks_to_array(results.pose_landmarks, N_POSE, with_visibility=True)
    lh_flat = _landmarks_to_array(results.left_hand_landmarks, N_HAND)
    rh_flat = _landmarks_to_array(results.right_hand_landmarks, N_HAND)

    # Normalize pose/hands using shoulder midpoint as center and shoulder
    # width as scale, so distance-from-camera and standing position don't
    # matter. Shoulders are pose landmarks 11 (left) and 12 (right).
    if results.pose_landmarks is not None:
        lm = results.pose_landmarks.landmark
        left_sh, right_sh = lm[11], lm[12]
        center = ((left_sh.x + right_sh.x) / 2.0, (left_sh.y + right_sh.y) / 2.0)
        scale = _dist(left_sh, right_sh)
    else:
        center, scale = (0.5, 0.5), 1.0

    pose_flat = _normalize_body_points(pose_flat, N_POSE, 4, center, scale)
    lh_flat = _normalize_body_points(lh_flat, N_HAND, 3, center, scale)
    rh_flat = _normalize_body_points(rh_flat, N_HAND, 3, center, scale)

    face_feats = _face_features(results.face_landmarks)

    return np.concatenate([pose_flat, lh_flat, rh_flat, face_feats])


FEATURE_LENGTH = N_POSE * 4 + N_HAND * 3 * 2 + 6