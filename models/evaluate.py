"""
evaluate.py — Evaluate trained road risk model.

Produces confusion matrix, per-class metrics, and SHAP summary plot.
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "road_risk_model.pkl")
DEFAULT_DATA  = os.path.join(ROOT, "data", "features.csv")
DEFAULT_OUT   = os.path.join(ROOT, "models")


def main():
    parser = argparse.ArgumentParser(description="Evaluate road risk model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data",  default=DEFAULT_DATA)
    parser.add_argument("--output-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # ── Load ──
    bundle = joblib.load(args.model)
    model     = bundle["model"]
    features  = bundle["features"]
    label_map = bundle["label_map"]

    df = pd.read_csv(args.data, low_memory=False)
    X = df[features].values
    y = df["Accident_Severity"].values - 1  # 0-indexed

    # Reproduce the same split
    _, X_temp, _, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_test, _, y_test, _ = train_test_split(
        X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp
    )

    y_pred = model.predict(X_test)

    # ── Confusion Matrix ──
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"{'':>10} {'Fatal':>10} {'Serious':>10} {'Slight':>10}")
    for i, label in enumerate(["Fatal", "Serious", "Slight"]):
        print(f"{label:>10} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")

    # ── Classification Report ──
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=[label_map[i] for i in sorted(label_map.keys())]
    ))

    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    # ── SHAP ──
    try:
        import shap
        print("\nGenerating SHAP summary plot ...")
        explainer = shap.TreeExplainer(model)
        # Use a sample for speed
        sample_idx = np.random.RandomState(42).choice(len(X_test), min(500, len(X_test)), replace=False)
        shap_values = explainer.shap_values(X_test[sample_idx])

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap.summary_plot(
            shap_values, X_test[sample_idx],
            feature_names=features,
            show=False,
        )
        shap_path = os.path.join(args.output_dir, "shap_summary.png")
        plt.savefig(shap_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"  ✅ SHAP plot saved → {shap_path}")
    except ImportError:
        print("  ⚠️  SHAP not installed, skipping SHAP analysis")
    except Exception as e:
        print(f"  ⚠️  SHAP error (non-critical): {e}")


if __name__ == "__main__":
    main()
