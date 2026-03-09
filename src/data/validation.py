from __future__ import annotations

import duckdb

from src.config import CFG


def assert_columns(con: duckdb.DuckDBPyConnection, table: str, required: set[str]) -> None:
    cols = con.execute(f"DESCRIBE {table}").df()["column_name"].tolist()
    missing = required.difference(set(cols))
    if missing:
        raise AssertionError(f"Table {table} missing columns: {sorted(missing)}")


def main() -> None:
    if not CFG.db_path.exists():
        raise FileNotFoundError("DuckDB not found. Run src/data/make_dataset.py first.")

    con = duckdb.connect(str(CFG.db_path), read_only=True)

    assert_columns(
        con, "calendar",
        {"date", "wm_yr_wk", "weekday", "wday", "month", "year",
         "event_name_1", "event_type_1", "event_name_2", "event_type_2",
         "snap_CA", "snap_TX", "snap_WI", "d"}
    )
    assert_columns(con, "sell_prices", {"store_id", "item_id", "wm_yr_wk", "sell_price"})
    assert_columns(con, "sales_wide", {"id", "item_id", "dept_id", "cat_id", "store_id", "state_id"})

    # Quick sanity
    for t in ["calendar", "sell_prices", "sales_wide"]:
        n = con.execute(f"SELECT COUNT(*) AS n FROM {t}").df()["n"].iloc[0]
        print(f"{t}: {n:,} rows")

    print("Validation OK.")


if __name__ == "__main__":
    main()