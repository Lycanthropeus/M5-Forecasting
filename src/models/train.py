from __future__ import annotations

import argparse

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.config import CFG
from src.evaluation.metrics import wrmsse_subset_bottom_level


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-series", type=int, default=200)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    args = parser.parse_args()

    set_seed(args.seed)

    train_path = CFG.modelling_dir / f"train_max{args.max_series}.parquet"
    valid_path = CFG.modelling_dir / f"valid_max{args.max_series}.parquet"

    if not (train_path.exists() and valid_path.exists()):
        raise FileNotFoundError("Run build_features.py first to generate train/valid parquet files.")

    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(valid_path)

    id_cols = {"id", "date", "d", "item_id", "dept_id", "cat_id", "store_id", "state_id"}
    target = "demand"
    feature_cols = [c for c in train_df.columns if c != target and c not in id_cols]

    X_train = train_df[feature_cols]
    y_train = train_df[target]
    X_valid = valid_df[feature_cols]
    y_valid = valid_df[target]

    model = LGBMRegressor(
        objective="poisson",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=128,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed,
        n_jobs=-1,
    )

    # MLflow: local file backend under Kaggle working directory (saved to Notebook Output)
    mlflow.set_tracking_uri(f"file:{(CFG.project_root / 'mlruns').as_posix()}")
    mlflow.set_experiment("m5_kaggle_baseline")

    with mlflow.start_run(run_name=f"lgbm_max{args.max_series}_seed{args.seed}"):
        mlflow.log_params(
            {
                "max_series": args.max_series,
                "seed": args.seed,
                "horizon": CFG.horizon,
                "objective": "poisson",
                "n_estimators": 400,
                "learning_rate": 0.05,
                "num_leaves": 128,
            }
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_valid)
        y_pred = np.maximum(0.0, y_pred)

        CFG.predictions_dir.mkdir(parents=True, exist_ok=True)
        pred_path = CFG.predictions_dir / "valid_predictions.parquet"
        pred_df = valid_df[["id", "date", "sell_price"]].copy()
        pred_df["y_true"] = y_valid.values.astype("float32")
        pred_df["y_pred"] = y_pred.astype("float32")
        pred_df.to_parquet(pred_path, index=False)

        # Example WRMSSE on subset
        score = wrmsse_subset_bottom_level(
            train_long=train_df[["id", "date", "demand", "sell_price"]],
            valid_pred=pred_df[["id", "date", "y_true", "y_pred", "sell_price"]],
            horizon=CFG.horizon,
        )

        mlflow.log_metric("wrmsse_subset_bottom_level", float(score))
        mlflow.log_artifact(str(pred_path))

        CFG.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = CFG.models_dir / "lgbm_baseline.txt"
        model.booster_.save_model(str(model_path))
        mlflow.log_artifact(str(model_path))

        print("Saved:")
        print("-", model_path)
        print("-", pred_path)
        print(f"WRMSSE (subset, bottom-level): {score:.6f}")


if __name__ == "__main__":
    main()