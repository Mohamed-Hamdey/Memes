"""
The actual project: two live windows.
  - "Camera" shows your webcam feed with the predicted label
  - "Meme" shows the meme image mapped to whatever you're currently doing

Usage:
    python live_demo.py

Press 'q' in either window to quit.
"""

import os
from collections import deque, Counter

import cv2
import joblib
import mediapipe as mp
import numpy as np

from utils import extract_features
import config

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def load_meme_images():
    images = {}
    for label, path in config.LABELS.items():
        if not os.path.exists(path):
            print(f"[warning] meme image not found for '{label}': {path}")
            continue
        img = cv2.imread(path)
        if img is None:
            print(f"[warning] could not read image for '{label}': {path}")
            continue
        images[label] = img
    return images


def main():
    clf = joblib.load(config.MODEL_PATH)
    meme_images = load_meme_images()
    if not meme_images:
        raise SystemExit("No meme images could be loaded. Check config.LABELS paths.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    history = deque(maxlen=config.SMOOTHING_WINDOW)
    current_meme_label = None

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            feats = extract_features(results).reshape(1, -1)
            pred = clf.predict(feats)[0]
            history.append(pred)

            # majority vote over recent frames to avoid flicker
            smoothed_label = Counter(history).most_common(1)[0][0]

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            cv2.putText(frame, f"Prediction: {smoothed_label}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Camera", frame)

            if smoothed_label != current_meme_label and smoothed_label in meme_images:
                current_meme_label = smoothed_label
                meme_img = meme_images[current_meme_label]
                cv2.imshow("Meme", meme_img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()