"""Per-image metrics of HED binarized at a fixed threshold on the external BIPED test set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_biped_models import BipedDataset, summarize_baseline  # noqa: E402
from hed_rl.metrics import binarize, boundary_f1_score, iou_score, precision_recall_f1  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--hed-dir", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    dataset = BipedDataset(Path(args.image_dir), Path(args.hed_dir), Path(args.gt_dir))
    rows: list[dict[str, object]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        binary = binarize(sample.hed, args.threshold).astype(np.float32)
        precision, recall, f1 = precision_recall_f1(binary, sample.gt)
        _, _, boundary_f1 = boundary_f1_score(binary, sample.gt)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "boundary_f1": float(boundary_f1),
                "iou": float(iou_score(binary, sample.gt)),
                "threshold": float(args.threshold),
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "hed_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_baseline(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
