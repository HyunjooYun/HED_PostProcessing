"""Run the post-processing ablation queue (profile x algorithm x seed) with restart support.

Training runs may execute in parallel (``--workers``); the evaluation phase always runs serially,
one process at a time, so the latency / memory numbers in ``eval_test/test_summary.json`` are not
distorted by CPU contention.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hed_rl.config import ABLATION_PROFILES
from hed_rl.manifest import MANIFEST_NAME, read_manifest

DONE_MARKER = ".done"


def run_dir_for(runs_dir: Path, profile: str, algorithm: str, seed: int) -> Path:
    return runs_dir / profile / algorithm / f"seed_{seed}"


def manifest_status(run_dir: Path, timesteps: int) -> str | None:
    if not (run_dir / MANIFEST_NAME).exists():
        return None
    manifest = read_manifest(run_dir)
    if manifest.get("requested_timesteps") != timesteps:
        return None
    return str(manifest.get("status"))


def needs_training(run_dir: Path, timesteps: int, resume: bool) -> bool:
    if not resume:
        return True
    return manifest_status(run_dir, timesteps) not in ("trained", "evaluated")


def needs_evaluation(run_dir: Path, split: str, resume: bool) -> bool:
    if not resume:
        return True
    return not ((run_dir / DONE_MARKER).exists() and (run_dir / f"eval_{split}" / f"{split}_summary.json").exists())


def run_logged(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
        log.flush()
        return subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def train_one(job: tuple[str, str, int], args: argparse.Namespace) -> tuple[tuple[str, str, int], int, float]:
    profile, algorithm, seed = job
    run_dir = run_dir_for(args.runs_dir, profile, algorithm, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / DONE_MARKER).unlink(missing_ok=True)
    relative = run_dir.relative_to(args.runs_dir).as_posix()
    command = [
        sys.executable, "main.py", "train",
        "--algorithm", algorithm,
        "--ablation-profile", profile,
        "--timesteps", str(args.timesteps),
        "--seed", str(seed),
        "--runs-dir", str(args.runs_dir),
        "--run-name", relative,
        "--torch-threads", str(args.torch_threads),
    ]
    started = time.time()
    code = run_logged(command, run_dir / "train.log")
    return job, code, time.time() - started


def evaluate_one(job: tuple[str, str, int], args: argparse.Namespace) -> int:
    profile, algorithm, seed = job
    run_dir = run_dir_for(args.runs_dir, profile, algorithm, seed)
    command = [sys.executable, "main.py", "evaluate-model", "--run-dir", str(run_dir), "--split", args.split, "--checkpoint", "best"]
    code = run_logged(command, run_dir / "eval.log")
    if code == 0:
        (run_dir / DONE_MARKER).write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", nargs="+", default=list(ABLATION_PROFILES), choices=list(ABLATION_PROFILES))
    parser.add_argument("--algorithms", nargs="+", default=["dqn", "ppo"], choices=["dqn", "ppo"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[24, 42, 123, 486, 999])
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs" / "ablation")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--phase", default="all", choices=["all", "train", "evaluate"])
    parser.add_argument("--workers", type=int, default=1, help="Parallel training processes")
    parser.add_argument("--torch-threads", type=int, default=None, help="PyTorch threads per training process (default 1 when workers > 1)")
    parser.add_argument("--resume", action="store_true", help="Skip runs that already finished the phase")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()
    if args.torch_threads is None:
        args.torch_threads = 1 if args.workers > 1 else 4

    # Seed-major order lets a single-seed pilot finish before the remaining seeds start.
    jobs = [(profile, algorithm, seed) for seed, profile, algorithm in itertools.product(args.seeds, args.profiles, args.algorithms)]
    failures: list[str] = []

    if args.phase in ("all", "train"):
        todo = [job for job in jobs if needs_training(run_dir_for(args.runs_dir, *job), args.timesteps, args.resume)]
        print(f"[train] {len(todo)}/{len(jobs)} runs to train with {args.workers} worker(s)", flush=True)
        if args.dry_run:
            for job in todo:
                print("  would train", job)
        else:
            with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
                for job, code, seconds in pool.map(lambda item: train_one(item, args), todo):
                    print(f"[train] {job} exit={code} {seconds / 60:.1f} min", flush=True)
                    if code != 0:
                        failures.append(f"train {job}")

    if args.phase in ("all", "evaluate"):
        todo = [
            job
            for job in jobs
            if f"train {job}" not in failures
            and manifest_status(run_dir_for(args.runs_dir, *job), args.timesteps) in ("trained", "evaluated")
            and needs_evaluation(run_dir_for(args.runs_dir, *job), args.split, args.resume)
        ]
        print(f"[evaluate] {len(todo)} runs to evaluate serially", flush=True)
        if not args.dry_run:
            for job in todo:
                code = evaluate_one(job, args)
                print(f"[evaluate] {job} exit={code}", flush=True)
                if code != 0:
                    failures.append(f"evaluate {job}")

    if failures:
        print("FAILED:", json.dumps(failures, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
