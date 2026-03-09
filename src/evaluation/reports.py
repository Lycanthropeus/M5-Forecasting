from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.config import CFG


def main() -> None:
    pred_path = CFG.predictions_dir / "valid_predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError("Missing predictions. Run src/models/train.py first.")

    df = pd.read_parquet(pred_path)
    series_ids = df["id"].unique()[:3]

    CFG.figures_dir.mkdir(parents=True, exist_ok=True)

    for sid in series_ids:
        s = df[df["id"] == sid].sort_values("date")
        plt.figure()
        plt.plot(s["date"], s["y_true"], label="true")
        plt.plot(s["date"], s["y_pred"], label="pred")
        plt.title(f"Validation horizon: {sid}")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        out = CFG.figures_dir / f"series_{sid}.png"
        plt.savefig(out, dpi=150)
        plt.close()

    print(f"Wrote figures to: {CFG.figures_dir}")


if __name__ == "__main__":
    main()