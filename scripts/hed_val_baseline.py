"""HED-Val: validation-optimized global threshold, plus HED-Fixed (0.50) and HED-ODS (0.55) re-evaluation.

Threshold selection uses the 100 validation images only. The selected threshold is written to JSON and then
applied to the 200 test HED maps without GT; test GT is read afterwards by the offline evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hed_rl.baselines import (  # noqa: E402
    GTAccessAudit,
    evaluate_binary_maps,
    infer_static_maps,
    load_validation,
    save_binary_maps,
    score_binary,
    select_with_tie_break,
    summarize_rows,
    split_sample_ids,
    write_rows,
)
from hed_rl.config import ParameterState, PostProcessConfig, get_ablation_spec  # noqa: E402
from hed_rl.manifest import atomic_write_json, git_info, package_versions, peak_memory_mb  # noqa: E402
from hed_rl.metrics import binarize  # noqa: E402

THRESHOLDS = [round(index / 100, 2) for index in range(1, 100)]


def search_threshold(validation, tolerance: float) -> list[dict[str, float]]:
    results = []
    evaluations = 0
    for threshold in THRESHOLDS:
        scores = {name: [] for name in ("precision", "recall", "iou", "boundary_f1")}
        for item in validation:
            binary = binarize(item.hed, threshold).astype(np.float32)
            metrics = score_binary(binary, item.gt, tolerance)
            for name in scores:
                scores[name].append(metrics[name])
            evaluations += 1
        bf1 = np.asarray(scores["boundary_f1"], dtype=np.float64)
        results.append(
            {
                "threshold": threshold,
                "mean_bf1": float(bf1.mean()),
                "std_bf1": float(bf1.std()),
                "mean_precision": float(np.mean(scores["precision"])),
                "mean_recall": float(np.mean(scores["recall"])),
                "mean_iou": float(np.mean(scores["iou"])),
            }
        )
    assert evaluations == len(THRESHOLDS) * len(validation)
    return results


def run_fixed_method(
    inputs_dir: Path, output_dir: Path, name: str, suffix: str, threshold: float, ids: list[str]
) -> tuple[list[dict[str, object]], list[str]]:
    """GT-free inference with a fixed threshold, then offline evaluation."""
    params = ParameterState(threshold=threshold).clip()
    with GTAccessAudit() as audit:
        maps = infer_static_maps(inputs_dir, "test", params, spec=get_ablation_spec("threshold_only"))
    maps_dir = output_dir / f"{suffix}_binary_maps"
    save_binary_maps(maps, maps_dir, suffix)
    rows = evaluate_binary_maps(maps_dir, inputs_dir, "test", suffix, ids, {"method": name, "threshold": threshold})
    return rows, audit.accesses


def plot_curve(search: list[dict[str, float]], threshold: float, path: Path) -> None:
    thresholds = np.array([row["threshold"] for row in search])
    means = np.array([row["mean_bf1"] for row in search])
    stds = np.array([row["std_bf1"] for row in search])
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(thresholds, means, color="#1f77b4")
    axis.fill_between(thresholds, means - stds, means + stds, alpha=0.12, color="#1f77b4")
    axis.axvline(threshold, color="#d62728", linestyle="--", label=f"HED-Val τ={threshold:.2f}")
    axis.axvline(0.5, color="#7f7f7f", linestyle=":", label="τ=0.50")
    axis.axvline(0.55, color="#2ca02c", linestyle=":", label="τ=0.55 (BSDS ODS)")
    axis.set_xlabel("threshold τ")
    axis.set_ylabel("validation mean boundary F1 (±1 SD over images)")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-dir", type=Path, default=PROJECT_ROOT / "inputs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "hed_val")
    parser.add_argument("--existing-ods-rows", type=Path, default=PROJECT_ROOT / "runs" / "paper_recheck" / "hed_ods055" / "test_rows.csv")
    parser.add_argument("--existing-fixed-rows", type=Path, default=PROJECT_ROOT / "runs" / "ods_binary_maps" / "test" / "rows.csv")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tolerance = PostProcessConfig().boundary_tolerance
    ids = split_sample_ids(args.inputs_dir)

    validation = load_validation(args.inputs_dir)
    started = time.perf_counter()
    search = search_threshold(validation, tolerance)
    search_seconds = time.perf_counter() - started
    write_rows(search, output_dir / "hed_val_threshold_search.csv")

    means = [row["mean_bf1"] for row in search]
    best = search[select_with_tie_break([(row["threshold"],) for row in search], means)]
    tied = [row["threshold"] for row in search if max(means) - row["mean_bf1"] <= 1e-12]
    threshold = best["threshold"]
    selection = {
        "method": "HED-Val",
        "selected_threshold": threshold,
        "val_mean_bf1": best["mean_bf1"],
        "val_std_bf1": best["std_bf1"],
        "criterion": "arithmetic mean of per-image boundary-aware F1 on validation, maximum",
        "tie_rule": "candidates within 1e-12 of the maximum; smallest threshold",
        "tied_candidates": tied,
        "threshold_range": [THRESHOLDS[0], THRESHOLDS[-1]],
        "step": 0.01,
        "num_candidates": len(THRESHOLDS),
        "validation_images": len(validation),
        "validation_evaluations": len(THRESHOLDS) * len(validation),
        "boundary_tolerance": tolerance,
        "search_wall_seconds": search_seconds,
        "note": "Best value within the candidate set; continuous-space optimality is not guaranteed.",
    }
    atomic_write_json(output_dir / "hed_val_selected_threshold.json", selection)

    methods = (
        ("HED-Val", "val", threshold, "hed_val_test_per_image.csv"),
        ("HED-Fixed", "fixed050", 0.5, "hed_fixed_050_test_per_image.csv"),
        ("HED-ODS", "ods055", 0.55, "hed_ods_055_test_per_image.csv"),
    )
    summaries: list[dict[str, object]] = []
    gt_accesses: dict[str, list[str]] = {}
    rows_by_method: dict[str, list[dict[str, object]]] = {}
    for name, suffix, value, file_name in methods:
        rows, accesses = run_fixed_method(args.inputs_dir, output_dir, name, suffix, value, ids)
        write_rows(rows, output_dir / file_name)
        rows_by_method[name] = rows
        gt_accesses[name] = accesses
        summaries.append(summarize_rows(rows, name, {"threshold": value}))
    write_rows(summaries, output_dir / "hed_val_test_summary.csv")

    checks: dict[str, float] = {}
    for name, path in (("HED-ODS", args.existing_ods_rows), ("HED-Fixed", args.existing_fixed_rows)):
        reference = pd.read_csv(path, dtype={"sample_id": str}).set_index("sample_id").sort_index()
        current = pd.DataFrame(rows_by_method[name]).set_index("sample_id").sort_index()
        assert list(reference.index) == list(current.index)
        checks[f"{name}_max_abs_diff_vs_existing"] = float(
            max((reference[c] - current[c]).abs().max() for c in ("boundary_f1", "iou", "precision", "recall", "f1"))
        )

    plot_curve(search, threshold, output_dir / "hed_val_threshold_curve.png")
    atomic_write_json(
        output_dir / "hed_val_run_manifest.json",
        {
            "experiment": "HED-Val / HED-Fixed / HED-ODS",
            "command": " ".join(sys.argv),
            "git": git_info(PROJECT_ROOT),
            "packages": package_versions(),
            "selected_threshold": threshold,
            "gt_map_accesses_during_test_inference": {k: len(v) for k, v in gt_accesses.items()},
            "consistency_checks": checks,
            "peak_memory_mb": peak_memory_mb(),
        },
    )
    print(json.dumps({"selection": selection, "summaries": summaries, "gt_accesses": {k: len(v) for k, v in gt_accesses.items()}, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
