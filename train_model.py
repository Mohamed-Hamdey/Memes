"""
Trains a classifier on data/dataset.csv and saves it to data/model.joblib.

Usage:
    python train_model.py
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import config


def main():
    df = pd.read_csv(config.DATASET_CSV)
    if df.empty:
        raise SystemExit("Dataset is empty. Run collect_data.py for each label first.")

    print("Samples per label:")
    print(df["label"].value_counts())

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\nHold-out accuracy:")
    print(classification_report(y_test, preds))

    joblib.dump(clf, config.MODEL_PATH)
    joblib.dump(sorted(y.unique().tolist()), config.LABELS_PATH)
    print(f"\nModel saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()