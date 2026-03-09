from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Reproducibility
    seed: int = 42

    # M5 competition
    horizon: int = 28  # h=28 per M5 guide

    # Kaggle filesystem
    kaggle_input_root: Path = Path("/kaggle/input")
    kaggle_working_root: Path = Path("/kaggle/working")

    # Project root (this file is /.../m5-forecasting/src/config.py)
    project_root: Path = Path(__file__).resolve().parents[1]

    # Local paths (within project root)
    data_dir: Path = project_root / "data"
    external_dir: Path = data_dir / "external"
    processed_dir: Path = data_dir / "processed"
    modelling_dir: Path = processed_dir / "modeling"
    predictions_dir: Path = processed_dir / "predictions"
    models_dir: Path = processed_dir / "models"
    db_path: Path = processed_dir / "m5.duckdb"

    reports_dir: Path = project_root / "reports"
    figures_dir: Path = reports_dir / "figures"

    # Expected files in Kaggle input
    calendar_csv: str = "calendar.csv"
    sell_prices_csv: str = "sell_prices.csv"
    sales_train_validation_csv: str = "sales_train_validation.csv"
    # sometimes present too:
    sales_train_evaluation_csv: str = "sales_train_evaluation.csv"
    sample_submission_csv: str = "sample_submission.csv"


CFG = Config()


def resolve_m5_input_dir() -> Path:
    # Allow override via env var for reproducibility
    override = os.environ.get("M5_INPUT_DIR")
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"M5_INPUT_DIR set but not found: {p}")

    root = CFG.kaggle_input_root
    if not root.exists():
        raise FileNotFoundError("This resolver is designed for Kaggle (/kaggle/input not found).")

    candidates = [p for p in root.iterdir() if p.is_dir()]
    # Prefer a directory containing calendar.csv (strong signal for M5)
    for p in candidates:
        if (p / CFG.calendar_csv).exists() and (p / CFG.sell_prices_csv).exists():
            return p

    # Fallback: if only one dataset attached, return it
    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        "Could not auto-resolve M5 input directory. Set M5_INPUT_DIR env var.\n"
        f"Candidates: {[c.name for c in candidates]}"
    )