"""Train the KNN visual acuity quiz model (40% branch of Eye Power prediction).

Input CSV columns expected:
  - accuracy_large:   fraction correct on large optotypes [0..1]
  - accuracy_medium:  fraction correct on medium optotypes [0..1]
  - accuracy_small:   fraction correct on small optotypes [0..1]
  - total_accuracy:   overall quiz accuracy [0..1]
  - avg_response_sec: mean response latency in seconds
  - target_diopter:   clinical refractive power in diopters (e.g., -1.50, 0.0, +0.75)

Example usage with real collected data:
  python training/train_eye_power_knn.py --csv data/quiz/visual_acuity_quiz.csv

You can also run with --generate-synthetic-demo to save a clearly labeled
synthetic CSV and verify the full training -> API -> frontend pipeline end-to-end.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "accuracy_large",
    "accuracy_medium",
    "accuracy_small",
    "total_accuracy",
    "avg_response_sec",
]
TARGET_COLUMN = "target_diopter"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def generate_synthetic_demo_csv(output_path: Path, n_samples: int = 320, seed: int = 42) -> Path:
    """Create a synthetic demo dataset ONLY for pipeline verification."""
    rng = np.random.default_rng(seed)
    # Simulate refractive errors from -5.00 D to +1.00 D (weighted around normal/mild myopia)
    severity = np.clip(rng.normal(loc=0.22, scale=0.25, size=n_samples), 0.0, 1.0)
    sign = rng.choice([-1.0, 1.0], size=n_samples, p=[0.85, 0.15])
    diopter = np.round(sign * (severity**1.35) * 5.0, 2)

    abs_d = np.abs(diopter)
    acc_large = np.clip(1.0 - 0.10 * np.maximum(abs_d - 2.0, 0.0) + rng.normal(0, 0.04, n_samples), 0.0, 1.0)
    acc_medium = np.clip(1.0 - 0.22 * np.maximum(abs_d - 0.75, 0.0) + rng.normal(0, 0.06, n_samples), 0.0, 1.0)
    acc_small = np.clip(1.0 - 0.42 * abs_d + rng.normal(0, 0.08, n_samples), 0.0, 1.0)
    total_acc = 0.3 * acc_large + 0.35 * acc_medium + 0.35 * acc_small
    avg_resp = np.clip(1.8 + 0.75 * abs_d + rng.normal(0, 0.45, n_samples), 0.8, 12.0)

    df = pd.DataFrame(
        {
            "accuracy_large": np.round(acc_large, 4),
            "accuracy_medium": np.round(acc_medium, 4),
            "accuracy_small": np.round(acc_small, 4),
            "total_accuracy": np.round(total_acc, 4),
            "avg_response_sec": np.round(avg_resp, 3),
            TARGET_COLUMN: diopter,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Train KNN visual acuity quiz regressor.")
    parser.add_argument("--csv", type=Path, help="Path to real quiz CSV dataset.")
    parser.add_argument(
        "--generate-synthetic-demo",
        action="store_true",
        help="Generate a synthetic demo CSV (labeled synthetic_demo in metadata) to test the pipeline.",
    )
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_synthetic = False
    if args.generate_synthetic_demo:
        csv_path = args.output_dir / "synthetic_quiz_demo.csv"
        generate_synthetic_demo_csv(csv_path, seed=args.seed)
        is_synthetic = True
        print(f"Generated SYNTHETIC DEMO CSV at {csv_path} (replace with real clinical data before final use).")
    elif args.csv:
        csv_path = args.csv
    else:
        raise SystemExit("Provide --csv <path> or --generate-synthetic-demo.")

    df = pd.read_csv(csv_path)
    missing = [c for c in [*FEATURE_COLUMNS, TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor()),
        ]
    )
    param_grid = {
        "knn__n_neighbors": [3, 5, 7, 9, 11, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    cv = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=args.seed)
    search = GridSearchCV(pipeline, param_grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1)
    search.fit(X, y)

    best_model = search.best_estimator_
    oof_preds = cross_val_predict(best_model, X, y, cv=cv)
    mae = float(mean_absolute_error(y, oof_preds))
    rmse = float(root_mean_squared_error(y, oof_preds))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "eye_power_knn.joblib"
    joblib.dump(best_model, model_path)

    meta = {
        "model_type": "StandardScaler + KNeighborsRegressor",
        "data_source": "synthetic_demo" if is_synthetic else str(csv_path),
        "is_synthetic_demo": is_synthetic,
        "num_samples": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
        "best_params": search.best_params_,
        "cv_mae_diopters": round(mae, 4),
        "cv_rmse_diopters": round(rmse, 4),
    }
    meta_path = args.output_dir / "eye_power_knn_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved KNN model to {model_path}")
    print(f"Saved metadata to {meta_path}")
    print(f"Best params: {search.best_params_} | CV MAE: {mae:.3f} D | CV RMSE: {rmse:.3f} D")


if __name__ == "__main__":
    main()
