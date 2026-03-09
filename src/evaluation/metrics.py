from __future__ import annotations

import numpy as np
import pandas as pd


def rmsse_scale(y_train: np.ndarray) -> float:
    """
    RMSSE denominator uses the training series, computed over the 'active selling' period
    (after first non-zero). This matches the M5 guide note on active selling periods.
    """
    y = np.asarray(y_train, dtype=float)

    # active selling period: start at first non-zero
    nz_idx = np.argmax(y != 0)
    if nz_idx == 0 and y[0] == 0:
        return 1.0  # all zeros
    y = y[nz_idx:]
    if len(y) < 2:
        return 1.0

    diffs = np.diff(y)
    denom = np.mean(diffs ** 2)
    return float(denom) if denom > 0 else 1.0


def rmsse(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = np.mean((y_true - y_pred) ** 2)
    denom = rmsse_scale(y_train)
    return float(np.sqrt(mse / denom))


def weights_last_horizon_dollar_sales(train_long: pd.DataFrame, horizon: int) -> pd.Series:
    """
    Weighting concept per M5 guide: compute cumulative actual dollar sales
    in the last 28 observations of the training sample (units * price).
    """
    df = train_long.sort_values(["id", "date"]).copy()
    df["rn"] = df.groupby("id").cumcount()
    df["n"] = df.groupby("id")["rn"].transform("max") + 1
    tail = df[df["rn"] >= (df["n"] - horizon)]

    dollars = (tail["demand"].astype(float) * tail["sell_price"].astype(float)).groupby(tail["id"]).sum()
    total = float(dollars.sum())
    if total <= 0:
        ids = df["id"].unique()
        return pd.Series(1.0 / len(ids), index=ids)
    return dollars / total


def wrmsse_subset_bottom_level(train_long: pd.DataFrame, valid_pred: pd.DataFrame, horizon: int = 28) -> float:
    """
    Example WRMSSE over the subset of bottom-level series present in valid_pred.
    Inputs:
      train_long columns: [id, date, demand, sell_price]
      valid_pred columns: [id, date, y_true, y_pred, sell_price]
    """
    w = weights_last_horizon_dollar_sales(train_long, horizon=horizon)

    score = 0.0
    for sid in valid_pred["id"].unique():
        t = train_long[train_long["id"] == sid].sort_values("date")
        v = valid_pred[valid_pred["id"] == sid].sort_values("date")
        score += float(w.get(sid, 0.0)) * rmsse(v["y_true"].values, v["y_pred"].values, t["demand"].values)
    return float(score)