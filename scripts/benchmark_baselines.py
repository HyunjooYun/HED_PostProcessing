"""Computational cost of the static baselines and RL policies under one protocol.

Each method runs in a fresh single process (no other workload should be running): 5 warm-up images, then
the 200 test images x 5 repeats, in-memory precomputed HED maps, CPU, PyTorch intra/inter-op threads = 1.
GT loading, BF1 and result saving are outside the timed region.

Post-processing latency = precomputed HED map -> final binary map. For RL this is the whole GT-free loop
(environment reset, observation features, deterministic policy, parameter updates, 30 post-processing passes).
"Pure post-processing" = only the run_postprocess calls inside that loop. Throughput = timed images / elapsed time.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPEATS = 5
WARMUP = 5
RL_METHODS = {
    "DQN-Full": ("full", "dqn"),
    "DQN-Threshold Only": ("threshold_only", "dqn"),
    "PPO-Full": ("full", "ppo"),
    "PPO-Threshold Only": ("threshold_only", "ppo"),
}
STATIC_METHODS = ("HED-Fixed", "HED-ODS", "HED-Val", "HED-Otsu", "HED-Val-Grid")
ALL_METHODS = STATIC_METHODS + tuple(RL_METHODS)


def run_worker(method: str, args: argparse.Namespace) -> dict[str, object]:
    import torch
    from stable_baselines3 import DQN, PPO  # noqa: F401  (imported in every worker so process footprints are comparable)

    from hed_rl.config import ParameterState, PostProcessConfig, get_ablation_spec
    from hed_rl.data import InferenceSample, discover_inference_split, load_image
    from hed_rl.env import HEDInferenceEnv
    from hed_rl.inference import load_model_with_profile
    from hed_rl.manifest import peak_memory_mb
    from hed_rl.metrics import binarize
    from hed_rl.otsu import compute_otsu_threshold
    from hed_rl.postprocess import run_postprocess

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = discover_inference_split(args.inputs_dir, "test")
    samples = [InferenceSample(p.sample_id, np.zeros(1), load_image(p.hed_path, grayscale=True)) for p in paths]
    if len(samples) != 200:
        raise RuntimeError(f"Expected 200 test images, found {len(samples)}")

    val = json.loads((args.hed_val_dir / "hed_val_selected_threshold.json").read_text())
    grid = json.loads((args.hed_val_dir / "hed_val_grid_selected_params.json").read_text())["selected"]
    grid_params = ParameterState(grid["threshold"], grid["blur_sigma"], int(grid["morphology_radius"]), grid["nms_strength"]).clip()
    full_spec = get_ablation_spec("full")

    env = None
    checkpoint = None
    if method in RL_METHODS:
        profile, algorithm = RL_METHODS[method]
        checkpoint = args.ablation_dir / profile / algorithm / f"seed_{args.rl_seed}" / "best_model" / "best_model.zip"
        model, spec, _ = load_model_with_profile(checkpoint)
        env = HEDInferenceEnv(samples, PostProcessConfig(), spec)

    def process(index: int) -> tuple[float, float]:
        if env is not None:
            env.postprocess_seconds = 0.0
            started = time.perf_counter()
            observation, _ = env.reset()
            truncated = False
            steps = 0
            while not truncated:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, _, truncated, _ = env.step(int(action))
                steps += 1
            elapsed = time.perf_counter() - started
            if steps != 30:
                raise RuntimeError(f"{method}: {steps} steps")
            return elapsed, env.postprocess_seconds
        hed = samples[index].hed
        started = time.perf_counter()
        if method == "HED-Fixed":
            binarize(hed, 0.5).astype(np.float32)
        elif method == "HED-ODS":
            binarize(hed, 0.55).astype(np.float32)
        elif method == "HED-Val":
            binarize(hed, val["selected_threshold"]).astype(np.float32)
        elif method == "HED-Otsu":
            binarize(hed, compute_otsu_threshold(hed)).astype(np.float32)
        else:
            run_postprocess(hed, grid_params, full_spec)
        elapsed = time.perf_counter() - started
        return elapsed, elapsed

    if env is not None:
        env.restart_sequence()
    for index in range(WARMUP):
        process(index)

    timings = np.zeros((REPEATS, len(samples)))
    pure = np.zeros((REPEATS, len(samples)))
    for repeat in range(REPEATS):
        if env is not None:
            env.restart_sequence()
        for index in range(len(samples)):
            elapsed, inner = process(index)
            timings[repeat, index] = elapsed * 1000.0
            pure[repeat, index] = inner * 1000.0
    image_mean = timings.mean(axis=0)
    pure_mean = pure.mean(axis=0)
    return {
        "method": method,
        "images": len(samples),
        "repeats": REPEATS,
        "warmup_images": WARMUP,
        "latency_ms_mean": float(image_mean.mean()),
        "latency_ms_sd": float(image_mean.std()),
        "pure_postprocess_ms_mean": float(pure_mean.mean()),
        "pure_postprocess_ms_sd": float(pure_mean.std()),
        "throughput_images_per_s": float(timings.size / (timings.sum() / 1000.0)),
        "peak_working_set_mib": peak_memory_mb(),
        "sample_ids": [s.sample_id for s in samples],
        "per_image_repeat_ms": timings.tolist(),
        "checkpoint": str(checkpoint) if checkpoint else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", choices=ALL_METHODS)
    parser.add_argument("--inputs-dir", type=Path, default=PROJECT_ROOT / "inputs")
    parser.add_argument("--hed-val-dir", type=Path, default=PROJECT_ROOT / "runs" / "hed_val")
    parser.add_argument("--ablation-dir", type=Path, default=PROJECT_ROOT / "runs" / "ablation")
    parser.add_argument("--rl-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.worker, args)))
        return

    output_dir = args.output_dir or args.hed_val_dir
    results = []
    for method in ALL_METHODS:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__)), "--worker", method, "--hed-val-dir", str(args.hed_val_dir),
             "--ablation-dir", str(args.ablation_dir), "--inputs-dir", str(args.inputs_dir), "--rl-seed", str(args.rl_seed)],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"{method} failed:\n{completed.stderr[-2000:]}")
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        results.append(result)
        print(f"{method}: {result['latency_ms_mean']:.3f} ms, {result['throughput_images_per_s']:.2f} img/s, {result['peak_working_set_mib']:.0f} MiB", flush=True)

    val = json.loads((args.hed_val_dir / "hed_val_selected_threshold.json").read_text())
    grid = json.loads((args.hed_val_dir / "hed_val_grid_selected_params.json").read_text())
    train_seconds: dict[str, float] = {}
    runs_table = args.ablation_dir / "report" / "runs_table.csv"
    if runs_table.exists():
        import pandas as pd

        table = pd.read_csv(runs_table)
        for method, (profile, algorithm) in RL_METHODS.items():
            block = table[(table["profile"] == profile) & (table["algorithm"] == algorithm)]
            train_seconds[method] = float(block["train_hours"].mean()) * 3600.0
    one_off = {
        "HED-Val": ("validation search", val["search_wall_seconds"]),
        "HED-Val-Grid": ("validation search (parallel workers)", grid["search_wall_seconds"]),
    }
    with (output_dir / "computational_cost.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "method", "latency_ms_mean", "latency_ms_sd", "pure_postprocess_ms_mean", "pure_postprocess_ms_sd",
            "throughput_images_per_s", "peak_working_set_mib", "one_off_cost_type", "one_off_cost_seconds", "rl_seed", "checkpoint",
        ])
        for r in results:
            if r["method"] in one_off:
                kind, seconds = one_off[r["method"]]
            elif r["method"] in train_seconds:
                kind, seconds = "training (mean over 5 seeds)", train_seconds[r["method"]]
            else:
                kind, seconds = "none", 0.0
            writer.writerow([
                r["method"], f"{r['latency_ms_mean']:.4f}", f"{r['latency_ms_sd']:.4f}",
                f"{r['pure_postprocess_ms_mean']:.4f}", f"{r['pure_postprocess_ms_sd']:.4f}",
                f"{r['throughput_images_per_s']:.2f}", f"{r['peak_working_set_mib']:.2f}", kind, f"{seconds:.1f}",
                args.rl_seed if r["checkpoint"] else "", r["checkpoint"] or "",
            ])
    with (output_dir / "hed_val_latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "repeat", "sample_id", "latency_ms"])
        for r in results:
            for repeat, row in enumerate(r["per_image_repeat_ms"], start=1):
                for sample_id, value in zip(r["sample_ids"], row):
                    writer.writerow([r["method"], repeat, sample_id, f"{value:.5f}"])
    (output_dir / "computational_cost_raw.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "per_image_repeat_ms"} for r in results], indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
