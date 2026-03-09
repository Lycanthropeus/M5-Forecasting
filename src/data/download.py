from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

from src.config import CFG, resolve_m5_input_dir


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def build_input_manifest(input_dir: Path) -> Dict:
    files = {}
    for name in [
        CFG.calendar_csv,
        CFG.sell_prices_csv,
        CFG.sales_train_validation_csv,
        CFG.sample_submission_csv,
        CFG.sales_train_evaluation_csv,
    ]:
        p = input_dir / name
        if p.exists():
            files[name] = {
                "path": str(p),
                "sha256": sha256(p),
                "bytes": p.stat().st_size,
            }

    return {
        "kaggle_dataset_dir": str(input_dir),
        "dataset_slug_guess": input_dir.name,  # best-effort
        "files": files,
    }


def main() -> None:
    input_dir = resolve_m5_input_dir()
    CFG.external_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = CFG.external_dir / "kaggle_input_manifest.json"

    manifest = build_input_manifest(input_dir)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest: {manifest_path}")
    print("Resolved input dir:", input_dir)
    print("Files found:", list(manifest["files"].keys()))


if __name__ == "__main__":
    main()