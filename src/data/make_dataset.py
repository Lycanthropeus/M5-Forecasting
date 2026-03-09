from __future__ import annotations

import duckdb

from src.config import CFG, resolve_m5_input_dir
from src.data.download import main as manifest_main


def main() -> None:
    # Record manifest + checksums first (reproducibility)
    manifest_main()

    input_dir = resolve_m5_input_dir()

    calendar = input_dir / CFG.calendar_csv
    prices = input_dir / CFG.sell_prices_csv
    sales = input_dir / CFG.sales_train_validation_csv

    if not (calendar.exists() and prices.exists() and sales.exists()):
        raise FileNotFoundError(
            f"Missing expected M5 files in {input_dir}. "
            "Check Kaggle input attachment and file names."
        )

    CFG.processed_dir.mkdir(parents=True, exist_ok=True)
    CFG.modelling_dir.mkdir(parents=True, exist_ok=True)
    CFG.predictions_dir.mkdir(parents=True, exist_ok=True)
    CFG.models_dir.mkdir(parents=True, exist_ok=True)
    CFG.figures_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(CFG.db_path))
    con.execute("PRAGMA threads=8;")
    con.execute("PRAGMA enable_progress_bar=true;")

    con.execute("CREATE OR REPLACE TABLE calendar AS SELECT * FROM read_csv_auto(?);", [str(calendar)])
    con.execute("CREATE OR REPLACE TABLE sell_prices AS SELECT * FROM read_csv_auto(?);", [str(prices)])
    con.execute("CREATE OR REPLACE TABLE sales_wide AS SELECT * FROM read_csv_auto(?);", [str(sales)])

    # Persist Parquet for faster reloads / portability
    con.execute(
        f"COPY calendar TO '{(CFG.processed_dir / 'calendar.parquet').as_posix()}' (FORMAT PARQUET);"
    )
    con.execute(
        f"COPY sell_prices TO '{(CFG.processed_dir / 'sell_prices.parquet').as_posix()}' (FORMAT PARQUET);"
    )
    con.execute(
        f"COPY sales_wide TO '{(CFG.processed_dir / 'sales_wide.parquet').as_posix()}' (FORMAT PARQUET);"
    )

    print("Ingested DuckDB + Parquet outputs created:")
    print("-", CFG.db_path)
    print("-", CFG.processed_dir / "calendar.parquet")
    print("-", CFG.processed_dir / "sell_prices.parquet")
    print("-", CFG.processed_dir / "sales_wide.parquet")


if __name__ == "__main__":
    main()