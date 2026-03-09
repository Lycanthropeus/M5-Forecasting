from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd

from src.config import CFG


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def load_sales_subset(con: duckdb.DuckDBPyConnection, max_series: int) -> pd.DataFrame:
    # Deterministic subset for reproducibility
    return con.execute(
        "SELECT * FROM sales_wide ORDER BY id LIMIT ?;",
        [int(max_series)],
    ).df()


def wide_to_long(sales_wide: pd.DataFrame) -> pd.DataFrame:
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    if not day_cols:
        raise ValueError("sales_wide has no d_* columns. Unexpected schema.")

    long = sales_wide.melt(
        id_vars=id_cols,
        value_vars=day_cols,
        var_name="d",
        value_name="demand",
    )
    long["demand"] = long["demand"].astype("float32")
    return long


def enrich(con: duckdb.DuckDBPyConnection, sales_long: pd.DataFrame) -> pd.DataFrame:
    cal = con.execute("SELECT * FROM calendar").df()
    cal["date"] = pd.to_datetime(cal["date"])
    out = sales_long.merge(cal, on="d", how="left")

    prices = con.execute("SELECT store_id, item_id, wm_yr_wk, sell_price FROM sell_prices").df()
    out = out.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    out["sell_price"] = out["sell_price"].fillna(0.0).astype("float32")

    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    df["dayofweek"] = df["date"].dt.dayofweek.astype("int16")
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype("int16")
    df["day"] = df["date"].dt.day.astype("int16")
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")

    for col in ["event_name_1", "event_name_2", "event_type_1", "event_type_2"]:
        df[col] = df[col].fillna("")

    df["has_event"] = ((df["event_name_1"] != "") | (df["event_name_2"] != "")).astype("int8")

    def snap_flag(row) -> int:
        if row["state_id"] == "CA":
            return int(row["snap_CA"])
        if row["state_id"] == "TX":
            return int(row["snap_TX"])
        if row["state_id"] == "WI":
            return int(row["snap_WI"])
        return 0

    df["snap"] = df.apply(snap_flag, axis=1).astype("int8")
    return df


def add_lags(df: pd.DataFrame, lags=(7, 28), rolls=(7, 28)) -> pd.DataFrame:
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    g = df.groupby("id", sort=False)

    for lag in lags:
        df[f"lag_{lag}"] = g["demand"].shift(lag).astype("float32")

    for win in rolls:
        df[f"roll_mean_{win}"] = g["demand"].shift(1).rolling(win).mean().astype("float32")
        df[f"roll_std_{win}"] = g["demand"].shift(1).rolling(win).std().astype("float32")

    lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("roll_")]
    df[lag_cols] = df[lag_cols].fillna(0.0)
    return df


def train_valid_split(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    g = df.groupby("id", sort=False)
    idx = g.cumcount()
    n = g["date"].transform("count")
    is_valid = idx >= (n - horizon)
    return df[~is_valid].copy(), df[is_valid].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-series", type=int, default=200)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    args = parser.parse_args()

    set_seed(args.seed)

    if not CFG.db_path.exists():
        raise FileNotFoundError("DuckDB not found. Run src/data/make_dataset.py first.")

    con = duckdb.connect(str(CFG.db_path), read_only=True)

    sales_wide = load_sales_subset(con, args.max_series)
    sales_long = wide_to_long(sales_wide)
    sales_long = enrich(con, sales_long)
    sales_long = add_time_features(sales_long)
    sales_long = add_lags(sales_long)

    train_df, valid_df = train_valid_split(sales_long, CFG.horizon)

    CFG.modelling_dir.mkdir(parents=True, exist_ok=True)
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    meta = train_df[meta_cols].drop_duplicates("id").reset_index(drop=True)

    train_path = CFG.modelling_dir / f"train_max{args.max_series}.parquet"
    valid_path = CFG.modelling_dir / f"valid_max{args.max_series}.parquet"
    meta_path = CFG.modelling_dir / f"series_meta_max{args.max_series}.parquet"

    train_df.to_parquet(train_path, index=False)
    valid_df.to_parquet(valid_path, index=False)
    meta.to_parquet(meta_path, index=False)

    print("Saved:")
    print("-", train_path)
    print("-", valid_path)
    print("-", meta_path)


if __name__ == "__main__":
    main()