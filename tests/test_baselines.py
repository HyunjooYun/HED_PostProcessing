import sys

import numpy as np
import pytest

from conftest import ROOT
from hed_rl.baselines import GTAccessAudit, evaluate_binary_maps, infer_static_maps, save_binary_maps, select_with_tie_break, split_sample_ids
from hed_rl.config import ParameterState, PostProcessConfig, get_ablation_spec
from hed_rl.data import load_gt_map, load_image
from hed_rl.metrics import boundary_f1_score
from hed_rl.postprocess import run_postprocess

sys.path.insert(0, str(ROOT / "scripts"))
import hed_val_grid as grid_module  # noqa: E402


def test_tie_break_prefers_smallest_key_within_epsilon():
    keys = [(0.3,), (0.1,), (0.2,)]
    assert select_with_tie_break(keys, [0.7, 0.7 - 5e-13, 0.7]) == 1
    assert select_with_tie_break(keys, [0.7, 0.7 - 1e-6, 0.7]) == 2
    assert select_with_tie_break(keys, [0.1, 0.9, 0.5]) == 1


def test_grid_matches_rl_reachable_values():
    grid = grid_module.build_grid()
    assert grid["threshold"] == [round(0.05 * k, 2) for k in range(1, 21)]
    assert grid["blur_sigma"] == [round(0.2 * k, 1) for k in range(1, 16)]
    assert grid["morphology_radius"] == list(range(1, 8))
    assert grid["nms_strength"] == [round(0.1 * k, 1) for k in range(2, 11)]
    assert grid_module.steps_needed(0.5, 1.0, 1, 0.5) == 0
    assert grid_module.steps_needed(1.0, 3.0, 7, 1.0) == 31
    assert grid_module.steps_needed(0.05, 0.2, 7, 0.2) == 9 + 4 + 6 + 3


def test_staged_scores_equal_full_pipeline(synthetic_inputs):
    config = PostProcessConfig()
    small = {"threshold": [0.3, 0.5], "blur_sigma": [0.2, 1.0], "morphology_radius": [1, 3], "nms_strength": [0.2, 0.6, 1.0]}
    hed = load_image(synthetic_inputs / "HED_map" / "val" / "val_0_edge.png", grayscale=True)
    gt = load_gt_map(synthetic_inputs, "val", "val_0")
    staged = grid_module.staged_scores(hed, gt, small, config.boundary_tolerance)
    for bi, sigma in enumerate(small["blur_sigma"]):
        for ti, threshold in enumerate(small["threshold"]):
            for ri, radius in enumerate(small["morphology_radius"]):
                for si, strength in enumerate(small["nms_strength"]):
                    params = ParameterState(threshold, sigma, radius, strength).clip()
                    expected = boundary_f1_score(run_postprocess(hed, params), gt, tolerance=config.boundary_tolerance)[2]
                    assert staged[bi, ti, ri, si] == pytest.approx(expected, abs=1e-12)


def test_static_inference_is_gt_free_and_evaluation_reads_gt(synthetic_inputs, tmp_path):
    params = ParameterState(threshold=0.4).clip()
    with GTAccessAudit() as audit:
        maps = infer_static_maps(synthetic_inputs, "test", params, spec=get_ablation_spec("threshold_only"))
    assert audit.accesses == []
    save_binary_maps(maps, tmp_path / "maps", "x")
    ids = split_sample_ids(synthetic_inputs)
    with GTAccessAudit() as audit:
        rows = evaluate_binary_maps(tmp_path / "maps", synthetic_inputs, "test", "x", ids, {"method": "m"})
    assert audit.accesses and len(rows) == len(ids) == 3
