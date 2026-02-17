"""
train.py — Train XGBoost classifier on STATS19 features.

70/20/10 stratified split (train/test/val).
Uses SMOTE oversampling for class balance + early stopping.
Saves model to models/road_risk_model.pkl
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA   = os.path.join(ROOT, "data", "features.csv")
DEFAULT_OUTPUT = os.path.join(ROOT, "models", "road_risk_model.pkl")

# Feature list (must match feature_engineering.py)
FEATURE_COLUMNS = [
    # "latitude", "longitude",  <-- Removed for generalization
    "Road_Type", "Speed_limit",
    "Junction_Detail", "Junction_Control",
    "Urban_or_Rural_Area",
    "Pedestrian_Crossing-Physical_Facilities",
    "Light_Conditions", "Weather_Conditions", "Road_Surface_Conditions",
    "hour", "day_of_week", "month",
    "is_rush_hour", "is_weekend", "is_dark",
    "total_casualties", "pedestrian_involved",
    "num_vehicles", "motorcycle_involved", "hgv_involved", "any_skidding",
]

TARGET = "Accident_Severity"


def main():
    parser = argparse.ArgumentParser(description="Train road risk model")
    parser.add_argument("--data",   default=DEFAULT_DATA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--max-depth",    type=int, default=8)
    parser.add_argument("--lr",           type=float, default=0.05)
    args = parser.parse_args()

    print("=" * 60)
    print("XGBoost Training Pipeline (SMOTE + Early Stopping)")
    print("=" * 60)

    # ── Load data ──
    df = pd.read_csv(args.data, low_memory=False)
    features = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[features].values
    y = df[TARGET].values

    # Remap severity to 0-indexed: 1→0, 2→1, 3→2
    y = y - 1

    print(f"  Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    class_dist = dict(zip(*np.unique(y, return_counts=True)))
    labels_map = {0: "Fatal", 1: "Serious", 2: "Slight"}
    print(f"  Original class distribution:")
    for cls, count in sorted(class_dist.items()):
        pct = count / len(y) * 100
        print(f"    {labels_map[cls]:>8}: {count:>6,} ({pct:.1f}%)")

    # ── 70/20/10 stratified split ──
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp
    )

    print(f"\n  Train: {len(X_train):,} | Test: {len(X_test):,} | Val: {len(X_val):,}")

    # ── SMOTE oversampling on training set ──
    print("\n  Applying SMOTE oversampling ...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    smote_dist = dict(zip(*np.unique(y_train_resampled, return_counts=True)))
    print(f"  Post-SMOTE distribution:")
    for cls, count in sorted(smote_dist.items()):
        pct = count / len(y_train_resampled) * 100
        print(f"    {labels_map[cls]:>8}: {count:>6,} ({pct:.1f}%)")
    print(f"  Total training samples: {len(X_train):,} → {len(X_train_resampled):,}")

    # ── Train XGBoost ──
    model = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        early_stopping_rounds=50,
    )

    print(f"\n  Training XGBoost ({args.n_estimators} estimators, "
          f"depth={args.max_depth}, lr={args.lr}, early_stop=50) ...")
    model.fit(
        X_train_resampled, y_train_resampled,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print(f"  Best iteration: {model.best_iteration}")

    # ── Evaluate ──
    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)
    y_pred_val   = model.predict(X_val)

    print(f"\n  Train accuracy: {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"  Test  accuracy: {accuracy_score(y_test,  y_pred_test):.4f}")
    print(f"  Val   accuracy: {accuracy_score(y_val,   y_pred_val):.4f}")

    print("\n  Test Classification Report:")
    print(classification_report(
        y_test, y_pred_test,
        target_names=[labels_map[i] for i in sorted(labels_map.keys())]
    ))

    # ── Save ──
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_data = {
        "model": model,
        "features": features,
        "target": TARGET,
        "label_map": labels_map,
    }
    joblib.dump(save_data, args.output)
    print(f"\n✅ Model saved → {args.output}")


if __name__ == "__main__":
    main()

