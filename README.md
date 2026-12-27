# HED Post-Processing RL

HED edge map post-processing parameter optimization scaffold based on the project plan.

## Implemented scope

- Paired dataset loader for `inputs/images`, `inputs/HED_map`, `inputs/GT_map`
- Post-processing pipeline with `threshold`, `blur_sigma`, `morphology_radius`, `nms_strength`
- Gymnasium environment for image-wise RL optimization
- Evaluation metrics: pixel-wise precision/recall/F1, IoU, boundary-tolerant F1
- Stable-Baselines3 training entry points for DQN and PPO
- CSV, JSON, PNG report export for baseline evaluation

## Project structure

- `main.py`: CLI entry point
- `hed_rl/data.py`: dataset discovery and loading
- `hed_rl/postprocess.py`: post-processing pipeline and action mapping
- `hed_rl/metrics.py`: F1, IoU, boundary-aware F1
- `hed_rl/env.py`: Gymnasium environment
- `hed_rl/training.py`: DQN and PPO training helpers
- `hed_rl/evaluation.py`: fixed-parameter evaluation
- `hed_rl/reporting.py`: CSV and plot export

## Current design choices

- Both DQN and PPO use the same discrete action space for fair comparison.
- Reward uses boundary-aware F1 as a practical approximation of the BPR-driven objective from the plan.
- One episode processes one image with up to 30 steps.
- Dataset traversal cycles through images split by split.

## Environment

The current virtual environment already works with the required packages in `requirements.txt`.

## Documentation

- Korean development guide: `docs/development_guide_ko.md`
- Release-note summary for the latest experiment update: `docs/release_note_seed486.md`

## Latest update

- Added DQN `q_max` logging and plot export alongside the existing DQN stability metrics.
- Trained additional seed-486 runs for both DQN and PPO with `200,000` timesteps.
- Exported shared DQN/PPO comparison plots under `runs/seed486_compare`.
- Updated all-seed aggregate summaries under `runs/all_seed_test_summary.csv` and `runs/all_seed_test_summary.md`.

## Seed 486 snapshot

Test-set summary for the latest seed-486 runs:

| method | reward_mean | binary_f1_mean | boundary_f1_mean | iou_mean |
| --- | ---: | ---: | ---: | ---: |
| HED baseline | 0.0000 | 0.4117 | 0.7551 | 0.2614 |
| DQN seed 486 | 22.5252 | 0.4088 | 0.7515 | 0.2591 |
| PPO seed 486 | 22.3334 | 0.3901 | 0.7262 | 0.2445 |

Relevant artifacts:

- DQN stability plot with Q-max: `runs/dqn_seed486_sqrt8/plots/dqn_stability_q_max.png`
- Shared training and evaluation plots: `runs/seed486_compare/`
- Paper-ready summary: `runs/paper_seed486_summary.md`

## Commands

Run a fixed baseline on the validation set:

```powershell
& ".venv/Scripts/python.exe" .\main.py baseline --split val --output-dir runs\baseline_val
```

Train DQN:

```powershell
& ".venv/Scripts/python.exe" .\main.py train --algorithm dqn --timesteps 200000 --run-name dqn_main
```

Train PPO:

```powershell
& ".venv/Scripts/python.exe" .\main.py train --algorithm ppo --timesteps 200000 --run-name ppo_main
```

Export 10 sample images from a trained model:

```powershell
& ".venv/Scripts/python.exe" .\main.py export-samples --model-path runs\dqn_main\dqn_final.zip --split test --num-samples 10 --output-dir runs\dqn_main\samples
```

GT-free inference and offline evaluation. `infer-model` never reads `GT_map` (fixed 30 steps, no reward); `evaluate-outputs` loads GT only afterwards. `evaluate-model` runs both stages:

```powershell
& ".venv/Scripts/python.exe" .\main.py infer-model --model-path runs\dqn_main\dqn_final.zip --split test --output-dir runs\dqn_main\infer_test
& ".venv/Scripts/python.exe" .\main.py evaluate-outputs --inference-dir runs\dqn_main\infer_test --split test
```

Verify GT-independence (inference without GT, identical outputs with/without GT, no `GT_map` access during inference, optional comparison with an existing rows CSV):

```powershell
& ".venv/Scripts/python.exe" .\scripts\verify_gt_free_inference.py --model-path runs\dqn_main\dqn_final.zip --reference-rows runs\dqn_main\test_eval\test_rows.csv
```

Generate shared DQN/PPO comparison graphs for the same metrics:

```powershell
& ".venv/Scripts/python.exe" .\main.py compare-runs --dqn-run-dir runs\dqn_sqrt8 --ppo-run-dir runs\ppo_sqrt8 --output-dir runs\sqrt8_compare
```

This writes merged CSV logs plus one-figure comparison plots such as `training_episode_reward_mean.png` and `eval_compare_reward_mean.png` into the output directory.

Launch TensorBoard:

```powershell
& ".venv/Scripts/python.exe" -m tensorboard.main --logdir runs
```

## Post-processing ablation study

Profiles (`hed_rl/config.py`): `full` (9 actions), `threshold_only` (3), `no_blur` (7), `no_morphology` (7), `no_nms` (7). A bypassed stage is skipped in the pipeline and its increase/decrease actions are removed from the action space; the observation stays 10-dimensional with the bypassed parameter coordinates set to 0.

During training, the best checkpoint is chosen by the validation final boundary-aware F1 mean of a fixed GT-free 30-step rollout (the same procedure as test inference); ties keep the earlier checkpoint. Each run writes `run_manifest.json` (profile, actions, seed, requested/actual timesteps, checkpoint, package versions, git commit).

```powershell
# single run: runs/ablation/no_blur/dqn/seed_42/
& ".venv/Scripts/python.exe" .\main.py train --algorithm dqn --ablation-profile no_blur --timesteps 200000 --seed 42 --runs-dir runs\ablation --run-name no_blur/dqn/seed_42
# GT-free inference (infer_test/) + offline evaluation (eval_test/) with the validation-selected checkpoint; profile comes from the manifest
& ".venv/Scripts/python.exe" .\main.py evaluate-model --run-dir runs\ablation\no_blur\dqn\seed_42
# whole queue (training in parallel, evaluation serial so latency numbers are not distorted); --resume skips finished runs
& ".venv/Scripts/python.exe" .\scripts\run_ablation.py --workers 8 --resume
# tables, figures, paired tests vs. Full and the Korean report in runs/ablation/report/
& ".venv/Scripts/python.exe" .\scripts\summarize_ablation.py --runs-dir runs\ablation
# unit tests
& ".venv/Scripts/python.exe" -m pytest tests
```

Models trained before the ablation support have no manifest and are treated as the `full` profile.

## HED-Val / HED-Val-Grid baselines

Static baselines selected on validation only (`docs/hed_val_results_ko.md`): `hed_val_baseline.py` (99 thresholds, HED-Val plus HED-Fixed 0.50 / HED-ODS 0.55 re-evaluation), `hed_val_grid.py` (exhaustive grid over all RL-producible parameter values), `benchmark_baselines.py` (latency / throughput / peak RAM, run alone) and `compare_baselines.py` (paired statistics, figures, report).

```powershell
& ".venv/Scripts/python.exe" .\scripts\hed_val_baseline.py
& ".venv/Scripts/python.exe" .\scripts\hed_val_grid.py --workers 28
& ".venv/Scripts/python.exe" .\scripts\benchmark_baselines.py
& ".venv/Scripts/python.exe" .\scripts\compare_baselines.py
```

## Verified smoke tests

- Baseline evaluation on `val`
- DQN training entry point with short smoke run
- PPO training entry point with short smoke run

## Next extensions

- Replace the boundary-aware F1 approximation with a stricter BPR implementation
- Add per-step CSV logging during RL training
- Save qualitative comparison images for HED, GT, baseline, DQN, and PPO outputs
- Add held-out evaluation script that loads trained checkpoints and exports split-wise summaries
