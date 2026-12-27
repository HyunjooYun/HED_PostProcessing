"""HED-Val-Grid: static optimization of all four post-processing parameters on the validation split.

The candidate grid is the exact set of values the RL agents can produce (same initial state, step sizes and clip
ranges). Every combination is scored with the same pipeline as ``run_postprocess``; the staged evaluation below only
shares intermediate results (blur -> threshold -> closing -> NMS) and is checked against ``run_postprocess`` in tests.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hed_rl.baselines import (  # noqa: E402
    GTAccessAudit,
    evaluate_binary_maps,
    infer_static_maps,
    save_binary_maps,
    select_with_tie_break,
    summarize_rows,
    split_sample_ids,
    write_rows,
)
from hed_rl.config import ParameterState, PostProcessConfig  # noqa: E402
from hed_rl.data import discover_split, load_gt_map, load_image  # noqa: E402
from hed_rl.manifest import atomic_write_json, git_info, package_versions, peak_memory_mb  # noqa: E402
from hed_rl.metrics import binarize, boundary_f1_score  # noqa: E402
from hed_rl.postprocess import _from_pil, _non_max_suppression_like, _to_pil  # noqa: E402

CONFIG = PostProcessConfig()
INITIAL = ParameterState().clip()


def build_grid() -> dict[str, list[float | int]]:
    """Values reachable from the initial state in whole steps, inside the clip ranges of ParameterState."""
    def reach(start: float, step: float, low: float, high: float, digits: int) -> list[float]:
        down = int(round((start - low) / step))
        up = int(round((high - start) / step))
        return [round(start + step * k, digits) for k in range(-down, up + 1)]

    return {
        "threshold": reach(INITIAL.threshold, CONFIG.threshold_step, 0.05, 1.0, 2),
        "blur_sigma": reach(INITIAL.blur_sigma, CONFIG.blur_step, 0.2, 3.0, 1),
        "morphology_radius": list(range(1, 8)),
        "nms_strength": reach(INITIAL.nms_strength, CONFIG.nms_step, 0.2, 1.0, 1),
    }


def steps_needed(threshold: float, blur: float, radius: int, nms: float) -> int:
    """Minimum number of RL actions to move from the initial state to this combination."""
    return int(
        round(abs(threshold - INITIAL.threshold) / CONFIG.threshold_step)
        + round(abs(blur - INITIAL.blur_sigma) / CONFIG.blur_step)
        + abs(radius - INITIAL.morphology_radius) // CONFIG.morphology_step
        + round(abs(nms - INITIAL.nms_strength) / CONFIG.nms_step)
    )


def staged_scores(hed: np.ndarray, gt: np.ndarray, grid: dict[str, list], tolerance: float) -> np.ndarray:
    """Boundary F1 for every combination, shape (blur, threshold, radius, nms); same ops as run_postprocess."""
    blurs, thresholds, radii, strengths = grid["blur_sigma"], grid["threshold"], grid["morphology_radius"], grid["nms_strength"]
    out = np.zeros((len(blurs), len(thresholds), len(radii), len(strengths)), dtype=np.float64)
    source = _to_pil(hed)
    for bi, sigma in enumerate(blurs):
        blurred = _from_pil(source.filter(ImageFilter.GaussianBlur(radius=sigma)))
        for ti, threshold in enumerate(thresholds):
            binary = binarize(blurred, threshold).astype(np.float32)
            binary_pil = _to_pil(binary)
            for ri, radius in enumerate(radii):
                size = max(3, radius * 2 + 1)
                dilated = _from_pil(binary_pil.filter(ImageFilter.MaxFilter(size=size)))
                closed = _from_pil(_to_pil(dilated).filter(ImageFilter.MinFilter(size=size)))
                for si, strength in enumerate(strengths):
                    result = binarize(_non_max_suppression_like(closed, strength), 0.5).astype(np.float32)
                    out[bi, ti, ri, si] = boundary_f1_score(result, gt, tolerance=tolerance)[2]
    return out


_STATE: dict[str, object] = {}


def _init_worker(inputs_dir: str, grid: dict[str, list]) -> None:
    _STATE["paths"] = discover_split(Path(inputs_dir), "val")
    _STATE["inputs_dir"] = Path(inputs_dir)
    _STATE["grid"] = grid


def _score_image(index: int) -> tuple[int, np.ndarray]:
    paths = _STATE["paths"][index]  # type: ignore[index]
    hed = load_image(paths.hed_path, grayscale=True)
    gt = load_gt_map(_STATE["inputs_dir"], "val", paths.sample_id)  # type: ignore[arg-type]
    return index, staged_scores(hed, gt, _STATE["grid"], CONFIG.boundary_tolerance)  # type: ignore[arg-type]


def run_search(inputs_dir: Path, grid: dict[str, list], workers: int) -> tuple[np.ndarray, float]:
    count = len(discover_split(inputs_dir, "val"))
    scores = [None] * count
    started = time.perf_counter()
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(inputs_dir), grid)) as pool:
        for done, (index, array) in enumerate(pool.imap_unordered(_score_image, range(count)), start=1):
            scores[index] = array
            if done % 10 == 0 or done == count:
                print(f"[grid] {done}/{count} images, {time.perf_counter() - started:.0f}s", flush=True)
    return np.stack(scores), time.perf_counter() - started  # (images, blur, thr, radius, nms)


def evaluate_test(inputs_dir: Path, output_dir: Path, name: str, suffix: str, params: ParameterState, ids: list[str]):
    with GTAccessAudit() as audit:
        maps = infer_static_maps(inputs_dir, "test", params)
    maps_dir = output_dir / f"{suffix}_binary_maps"
    save_binary_maps(maps, maps_dir, suffix)
    extra = {"method": name, **params.to_dict()}
    return evaluate_binary_maps(maps_dir, inputs_dir, "test", suffix, ids, extra), audit.accesses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-dir", type=Path, default=PROJECT_ROOT / "inputs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "hed_val")
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--max-steps", type=int, default=CONFIG.max_episode_steps)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = build_grid()
    combos = list(itertools.product(grid["threshold"], grid["blur_sigma"], grid["morphology_radius"], grid["nms_strength"]))
    print({k: len(v) for k, v in grid.items()}, "combinations", len(combos), flush=True)

    scores, wall = run_search(args.inputs_dir, grid, args.workers)
    images = scores.shape[0]
    mean = scores.mean(axis=0)
    std = scores.std(axis=0)

    rows = []
    for ti, bi, ri, si in itertools.product(range(len(grid["threshold"])), range(len(grid["blur_sigma"])), range(len(grid["morphology_radius"])), range(len(grid["nms_strength"]))):
        threshold, blur, radius, nms = grid["threshold"][ti], grid["blur_sigma"][bi], grid["morphology_radius"][ri], grid["nms_strength"][si]
        needed = steps_needed(threshold, blur, radius, nms)
        rows.append(
            {
                "threshold": threshold, "blur_sigma": blur, "morphology_radius": radius, "nms_strength": nms,
                "mean_bf1": float(mean[bi, ti, ri, si]), "std_bf1": float(std[bi, ti, ri, si]),
                "steps_needed": needed, "rl_reachable": needed <= args.max_steps,
            }
        )
    write_rows(rows, output_dir / "hed_val_grid_search.csv")

    def pick(subset: list[dict[str, object]]) -> dict[str, object]:
        keys = [(r["threshold"], r["blur_sigma"], r["morphology_radius"], r["nms_strength"]) for r in subset]
        return subset[select_with_tie_break(keys, [r["mean_bf1"] for r in subset])]

    best_all = pick(rows)
    best_reach = pick([r for r in rows if r["rl_reachable"]])
    unreachable = sum(1 for r in rows if not r["rl_reachable"])
    top = sorted(rows, key=lambda r: -r["mean_bf1"])[:10]

    def as_params(row: dict[str, object]) -> ParameterState:
        return ParameterState(row["threshold"], row["blur_sigma"], int(row["morphology_radius"]), row["nms_strength"])

    ids = split_sample_ids(args.inputs_dir)
    test_rows, accesses = evaluate_test(args.inputs_dir, output_dir, "HED-Val-Grid", "valgrid", as_params(best_all), ids)
    write_rows(test_rows, output_dir / "hed_val_grid_test_per_image.csv")
    summary = summarize_rows(test_rows, "HED-Val-Grid", as_params(best_all).to_dict())
    same = (
        best_all["threshold"], best_all["blur_sigma"], best_all["morphology_radius"], best_all["nms_strength"]
    ) == (best_reach["threshold"], best_reach["blur_sigma"], best_reach["morphology_radius"], best_reach["nms_strength"])
    reach_summary = None
    if not same:
        reach_rows, _ = evaluate_test(args.inputs_dir, output_dir, "HED-Val-Grid-Reachable", "valgrid_reach", as_params(best_reach), ids)
        write_rows(reach_rows, output_dir / "hed_val_grid_reachable_test_per_image.csv")
        reach_summary = summarize_rows(reach_rows, "HED-Val-Grid-Reachable", as_params(best_reach).to_dict())

    selected = {
        "method": "HED-Val-Grid",
        "strategy": "exhaustive grid over all RL-producible parameter values; validation only",
        "grid_values": grid,
        "combinations": len(combos),
        "validation_images": images,
        "validation_evaluations": len(combos) * images,
        "tie_rule": "mean BF1 within 1e-12 of the maximum; lexicographically smallest (threshold, blur_sigma, morphology_radius, nms_strength)",
        "selected": {k: best_all[k] for k in ("threshold", "blur_sigma", "morphology_radius", "nms_strength", "mean_bf1", "std_bf1", "steps_needed", "rl_reachable")},
        "selected_reachable_within_max_steps": {k: best_reach[k] for k in ("threshold", "blur_sigma", "morphology_radius", "nms_strength", "mean_bf1", "steps_needed")},
        "same_as_reachable_best": same,
        "max_steps": args.max_steps,
        "unreachable_combinations": unreachable,
        "top10_validation": top,
        "search_wall_seconds": wall,
        "search_workers": args.workers,
        "test_summary": summary,
        "test_summary_reachable": reach_summary,
        "gt_map_accesses_during_test_inference": len(accesses),
    }
    atomic_write_json(output_dir / "hed_val_grid_selected_params.json", selected)
    atomic_write_json(
        output_dir / "hed_val_grid_run_manifest.json",
        {"command": " ".join(sys.argv), "git": git_info(PROJECT_ROOT), "packages": package_versions(), "peak_memory_mb_main_process": peak_memory_mb()},
    )
    print(json.dumps({k: selected[k] for k in ("selected", "selected_reachable_within_max_steps", "same_as_reachable_best", "unreachable_combinations", "search_wall_seconds", "test_summary")}, indent=2, default=str))


if __name__ == "__main__":
    main()
