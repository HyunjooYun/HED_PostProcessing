import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import summarize_ablation as sa  # noqa: E402

IMAGES = [f"img{i}" for i in range(8)]


def write_run(runs_dir, profile, algorithm, seed, boundary_f1):
    run_dir = runs_dir / profile / algorithm / f"seed_{seed}"
    (run_dir / "eval_test").mkdir(parents=True)
    columns = {"sample_id": IMAGES, "steps": 30}
    for name in sa.PARAMS:
        for suffix in ("initial", "final", "mean", "std"):
            columns[f"{name}_{suffix}"] = 0.5
    frame = pd.DataFrame(columns)
    frame["threshold_final"] = 0.6
    for metric in ("precision", "recall", "f1", "iou"):
        frame[metric] = 0.3
    frame["boundary_f1"] = boundary_f1
    frame.to_csv(run_dir / "eval_test" / "test_rows.csv", index=False)
    (run_dir / "eval_test" / "test_summary.json").write_text(json.dumps({"efficiency": {"loop_ms_per_image_mean": 10.0}}), encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"best_checkpoint": {"timestep": 3000, "val_bf1_mean": 0.7}, "actual_timesteps": 5000, "train_elapsed_seconds": 3600}),
        encoding="utf-8",
    )


@pytest.fixture()
def fixture_runs(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.random(len(IMAGES))
    for seed in (1, 2):
        write_run(tmp_path, "full", "dqn", seed, base + seed * 0.1)
        write_run(tmp_path, "no_blur", "dqn", seed, base + seed * 0.1 - 0.2)
        write_run(tmp_path, "no_nms", "dqn", seed, base + seed * 0.1)
    return tmp_path, base


def test_seed_average_then_paired_difference_matches_hand_calculation(fixture_runs):
    runs_dir, base = fixture_runs
    per_image, run_table = sa.load_runs(runs_dir)
    assert len(per_image) == 3 * 2 * len(IMAGES) and len(run_table) == 6
    assert run_table["train_hours"].iloc[0] == pytest.approx(1.0)

    seed_mean = sa.seed_mean_per_image(per_image)
    full = seed_mean[seed_mean["profile"] == "full"].set_index("sample_id")["boundary_f1"].sort_index()
    assert np.allclose(full.to_numpy(), base + 0.15)

    tests = sa.compare_to_full(seed_mean, "boundary_f1", n_boot=200)
    no_blur = tests[tests["profile"] == "no_blur"].iloc[0]
    assert no_blur["mean_diff"] == pytest.approx(-0.2)
    assert no_blur["ci95_low"] == pytest.approx(-0.2) and no_blur["ci95_high"] == pytest.approx(-0.2)
    no_nms = tests[tests["profile"] == "no_nms"].iloc[0]
    assert no_nms["mean_diff"] == pytest.approx(0.0) and no_nms["wilcoxon_p"] == 1.0
    # Holm over the two comparisons: smallest p multiplied by 2, bounded by 1.
    smallest = tests["wilcoxon_p"].min()
    assert tests["wilcoxon_p_holm"].min() == pytest.approx(min(1.0, 2 * smallest))


def test_profile_summary_reports_seed_level_std(fixture_runs):
    runs_dir, base = fixture_runs
    _, run_table = sa.load_runs(runs_dir)
    summary = sa.summarize_profiles(run_table)
    full = summary[summary["profile"] == "full"].iloc[0]
    seed_means = [float((base + 0.1).mean()), float((base + 0.2).mean())]
    assert full["boundary_f1"] == pytest.approx(np.mean(seed_means))
    assert full["boundary_f1_std"] == pytest.approx(np.std(seed_means))
    assert full["n_seeds"] == 2
