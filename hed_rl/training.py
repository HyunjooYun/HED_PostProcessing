from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import torch as th
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import FULL_PROFILE, AblationSpec, ExperimentConfig, PostProcessConfig, get_ablation_spec
from .data import DatasetIndex
from .env import HEDEdgeEnv
from .manifest import MANIFEST_NAME, atomic_write_json, build_manifest, update_manifest
from .reporting import write_eval_plots, write_metric_records_csv, write_stability_plots, write_training_plots
from .tracking import DQNStabilityCallback, EvaluationTraceCallback, PPOStabilityCallback, TrainingMetricsCallback


def build_env(
    inputs_dir: Path,
    split: str,
    postprocess_config: PostProcessConfig,
    cycle_images: bool,
    ablation: AblationSpec = FULL_PROFILE,
) -> HEDEdgeEnv:
    dataset = DatasetIndex(inputs_dir, split)
    return HEDEdgeEnv(dataset, postprocess_config, cycle_images=cycle_images, ablation=ablation)


def train_model(
    algorithm: str,
    config: ExperimentConfig,
    postprocess_config: PostProcessConfig,
    run_name: str,
    ablation: AblationSpec | str = FULL_PROFILE,
    torch_threads: int | None = None,
):
    ablation = get_ablation_spec(ablation)
    if torch_threads is not None:
        th.set_num_threads(torch_threads)
    config.ensure_directories()
    train_env = DummyVecEnv([
        lambda: Monitor(build_env(config.inputs_dir, "train", postprocess_config, config.cycle_images, ablation))
    ])
    run_dir = config.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stale_best = run_dir / "best_model"
    if stale_best.exists():
        for stale_file in stale_best.glob("*"):
            stale_file.unlink()
    manifest = build_manifest(algorithm, ablation, config, postprocess_config)
    atomic_write_json(run_dir / MANIFEST_NAME, manifest)
    csv_dir = run_dir / "csv_logs"
    plot_dir = run_dir / "plots"
    csv_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    if algorithm.lower() == "dqn":
        model = DQN(
            "MlpPolicy",
            train_env,
            verbose=1,
            learning_starts=1_000,
            buffer_size=50_000,
            tensorboard_log=str(run_dir / "tensorboard"),
            seed=config.seed,
        )
    elif algorithm.lower() == "ppo":
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            n_steps=512,
            batch_size=128,
            tensorboard_log=str(run_dir / "tensorboard"),
            seed=config.seed,
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    training_callback = TrainingMetricsCallback(
        algorithm.lower(),
        log_interval=1_000,
        output_path=csv_dir / "training_metrics.csv",
    )
    evaluation_callback = EvaluationTraceCallback(
        algorithm.lower(),
        config,
        postprocess_config,
        run_dir,
        log_interval=1_000,
        output_path=csv_dir / "eval_compare_metrics.csv",
        ablation=ablation,
    )
    callbacks = [training_callback, evaluation_callback]
    if algorithm.lower() == "dqn":
        stability_callback = DQNStabilityCallback(log_interval=1_000, output_path=csv_dir / "dqn_stability_metrics.csv")
    else:
        stability_callback = PPOStabilityCallback(log_interval=1_000, output_path=csv_dir / "ppo_stability_metrics.csv")
    callbacks.append(stability_callback)

    started = time.perf_counter()
    model.learn(total_timesteps=config.train_timesteps, callback=CallbackList(callbacks), progress_bar=False)
    elapsed_seconds = time.perf_counter() - started
    model.save(str(run_dir / f"{algorithm.lower()}_final"))
    model.save(str(run_dir / "final_model"))

    write_metric_records_csv(training_callback.records, csv_dir / "training_metrics.csv")
    write_training_plots(training_callback.records, plot_dir)
    write_metric_records_csv(evaluation_callback.records, csv_dir / "eval_compare_metrics.csv")
    write_eval_plots(evaluation_callback.records, plot_dir)

    if algorithm.lower() == "dqn":
        write_metric_records_csv(stability_callback.records, csv_dir / "dqn_stability_metrics.csv")
        write_stability_plots("dqn", stability_callback.records, plot_dir)
    else:
        write_metric_records_csv(stability_callback.records, csv_dir / "ppo_stability_metrics.csv")
        write_stability_plots("ppo", stability_callback.records, plot_dir)
    best_exists = (run_dir / "best_model" / "best_model.zip").exists()
    update_manifest(
        run_dir,
        status="trained",
        completed_at=datetime.now(timezone.utc).isoformat(),
        actual_timesteps=int(model.num_timesteps),
        train_elapsed_seconds=elapsed_seconds,
        final_checkpoint={"path": "final_model.zip", "timestep": int(model.num_timesteps)},
        best_checkpoint=(
            {
                "path": "best_model/best_model.zip",
                "timestep": evaluation_callback.best_timestep,
                "val_bf1_mean": evaluation_callback.best_score,
            }
            if best_exists
            else None
        ),
    )
    return run_dir