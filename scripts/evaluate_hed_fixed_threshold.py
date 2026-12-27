from __future__ import annotations

import argparse
import json
from pathlib import Path

from hed_rl.config import ExperimentConfig
from hed_rl.data import DatasetIndex
from hed_rl.evaluation import summarize_rows
from hed_rl.ods import evaluate_hed_threshold
from hed_rl.reporting import write_rows_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-image metrics of HED binarized at a fixed threshold.")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    dataset = DatasetIndex(ExperimentConfig().inputs_dir, args.split)
    rows = evaluate_hed_threshold(dataset, args.threshold)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows_csv(rows, output_dir / f"{args.split}_rows.csv")
    summary = summarize_rows(rows)
    (output_dir / f"{args.split}_summary.json").write_text(
        json.dumps({"threshold": args.threshold, **summary}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
