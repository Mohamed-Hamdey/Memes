import argparse
import csv
import os
import time

import cv2
import mediapipe as mp

from utils import extract_features, FEATURE_LENGTH
import config

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def ensure_csv_header(path, n_features):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"feature_{i}" for i in range(n_features)] + ["label"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Which label from config.LABELS you're recording")
    parser.add_argument("--samples", type=int, default=config.SAMPLES_PER_LABEL)
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args()

    if args.label not in config.LABELS:
        raise SystemExit(
            f"'{args.label}' is not in config.LABELS. Options: {list(config.LABELS.keys())}"
        )

    ensure_csv_header(config.DATASET_CSV, FEATURE_LENGTH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    collected = 0
    rows_buffer = []

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        # Countdown phase
        start = time.time()
        while time.time() - start < args.countdown:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            remaining = args.countdown - int(time.time() - start)
            cv2.putText(frame, f"Get ready for '{args.label}': {remaining}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.imshow("Data Collection", frame)
            cv2.waitKey(1)

        # Collection phase
        while collected < args.samples:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            feats = extract_features(results)
            rows_buffer.append(list(feats) + [args.label])
            collected += 1

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            cv2.putText(frame, f"Recording '{args.label}': {collected}/{args.samples}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Data Collection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    with open(config.DATASET_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows_buffer)

    print(f"Saved {len(rows_buffer)} samples for label '{args.label}' to {config.DATASET_CSV}")


if __name__ == "__main__":
    main()