"""Static (non-RL) baselines selected on validation: shared helpers.

Selection uses validation GT only. Test inference reads HED maps only; GT is loaded afterwards by
``evaluate_binary_maps``.
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import FULL_PROFILE, AblationSpec, ParameterState, PostProcessConfig
from .data import discover_inference_split, discover_split, load_gt_map, load_image
from .metrics import boundary_f1_score, iou_score, precision_recall_f1
from .postprocess import run_postprocess

TIE_EPS = 1e-12
METRIC_COLUMNS = ("precision", "recall", "f1", "boundary_f1", "iou")


def select_with_tie_break(keys: list[tuple], means: list[float], eps: float = TIE_EPS) -> int:
    """Index of the best candidate: highest mean, ties within ``eps`` resolved by the smallest key."""
    best = max(means)
    eligible = [index for index, value in enumerate(means) if best - value <= eps]
    return min(eligible, key=lambda index: keys[index])


def score_binary(binary: np.ndarray, gt: np.ndarray, tolerance: float | None = None) -> dict[str, float]:
    tolerance = PostProcessConfig().boundary_tolerance if tolerance is None else tolerance
    precision, recall, f1 = precision_recall_f1(binary, gt)
    _, _, boundary_f1 = boundary_f1_score(binary, gt, tolerance=tolerance)
    return {"precision": precision, "recall": recall, "f1": f1, "boundary_f1": boundary_f1, "iou": iou_score(binary, gt)}


@dataclass(slots=True)
class LabeledMap:
    sample_id: str
    hed: np.ndarray
    gt: np.ndarray


def load_validation(inputs_dir: Path, split: str = "val") -> list[LabeledMap]:
    """HED maps with GT. Only for parameter selection on the validation split."""
    return [
        LabeledMap(p.sample_id, load_image(p.hed_path, grayscale=True), load_gt_map(inputs_dir, split, p.sample_id))
        for p in discover_split(inputs_dir, split)
    ]


def split_sample_ids(inputs_dir: Path, split: str = "test") -> list[str]:
    return [p.sample_id for p in discover_inference_split(inputs_dir, split)]


class GTAccessAudit:
    """Counts file operations touching ``GT_map`` while active (audit hook cannot be removed, so it is gated)."""

    _installed = False
    _active = False
    log: list[str] = []

    @classmethod
    def _hook(cls, event: str, args: tuple) -> None:
        if cls._active and event in {"open", "os.listdir", "os.scandir", "os.stat"} and args:
            target = args[0]
            if isinstance(target, (str, bytes, Path)) and "gt_map" in str(target).lower():
                cls.log.append(f"{event}: {target}")

    def __enter__(self) -> "GTAccessAudit":
        if not GTAccessAudit._installed:
            sys.addaudithook(GTAccessAudit._hook)
            GTAccessAudit._installed = True
        GTAccessAudit.log = []
        GTAccessAudit._active = True
        return self

    def __exit__(self, *exc: object) -> None:
        GTAccessAudit._active = False

    @property
    def accesses(self) -> list[str]:
        return list(GTAccessAudit.log)


def infer_static_maps(
    inputs_dir: Path,
    split: str,
    params: ParameterState,
    spec: AblationSpec = FULL_PROFILE,
) -> dict[str, np.ndarray]:
    """GT-free: apply one fixed parameter set to every HED map of the split."""
    maps: dict[str, np.ndarray] = {}
    for paths in discover_inference_split(inputs_dir, split):
        hed = load_image(paths.hed_path, grayscale=True)
        maps[paths.sample_id] = run_postprocess(hed, params, spec)
    return maps


def save_binary_maps(maps: dict[str, np.ndarray], output_dir: Path, suffix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample_id, binary in maps.items():
        Image.fromarray((binary > 0.5).astype(np.uint8) * 255, mode="L").save(output_dir / f"{sample_id}_{suffix}.png")


def evaluate_binary_maps(
    maps_dir: Path,
    inputs_dir: Path,
    split: str,
    suffix: str,
    sample_ids: list[str],
    extra: dict[str, object],
) -> list[dict[str, object]]:
    """Offline evaluation of saved maps. This is the only place the test GT is read."""
    rows: list[dict[str, object]] = []
    for sample_id in sample_ids:
        binary = load_image(maps_dir / f"{sample_id}_{suffix}.png", grayscale=True)
        gt = load_gt_map(inputs_dir, split, sample_id)
        rows.append({"sample_id": sample_id, **extra, **score_binary(binary, gt)})
    return rows


def write_rows(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict[str, object]], method: str, extra: dict[str, object]) -> dict[str, object]:
    summary: dict[str, object] = {"method": method, **extra, "count": len(rows)}
    for name in METRIC_COLUMNS:
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_std"] = float(values.std())
    return summary
