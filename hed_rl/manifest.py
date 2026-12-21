from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import AblationSpec, ExperimentConfig, PostProcessConfig, get_ablation_spec

MANIFEST_NAME = "run_manifest.json"
PACKAGES = ("stable-baselines3", "torch", "numpy", "gymnasium", "Pillow", "scipy", "pandas", "matplotlib")


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temp_path, path)


def git_info(project_root: Path) -> dict[str, object]:
    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=project_root, capture_output=True, text=True, timeout=30, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = run("status", "--porcelain", "--", "hed_rl", "main.py")
    return {"commit": run("rev-parse", "HEAD"), "code_dirty": bool(status) if status is not None else None}


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(
    algorithm: str,
    spec: AblationSpec,
    config: ExperimentConfig,
    postprocess_config: PostProcessConfig,
) -> dict[str, object]:
    return {
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": algorithm.lower(),
        "profile": spec.to_dict(),
        "action_space_size": len(spec.active_actions),
        "seed": config.seed,
        "requested_timesteps": config.train_timesteps,
        "actual_timesteps": None,
        "checkpoint_selection": {
            "criterion": "validation final boundary-aware F1 mean (fixed GT-free 30-step rollout)",
            "tie_break": "earliest timestep",
            "eval_interval_timesteps": 1_000,
        },
        "best_checkpoint": None,
        "final_checkpoint": None,
        "data": {
            "train_split": "train",
            "validation_split": "val",
            "test_split": "test",
            "boundary_tolerance": postprocess_config.boundary_tolerance,
            "max_episode_steps": postprocess_config.max_episode_steps,
        },
        "git": git_info(config.project_root),
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def read_manifest(run_dir: Path) -> dict[str, object]:
    path = run_dir / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"No {MANIFEST_NAME} in {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def update_manifest(run_dir: Path, **fields: object) -> dict[str, object]:
    manifest = read_manifest(run_dir)
    manifest.update(fields)
    atomic_write_json(run_dir / MANIFEST_NAME, manifest)
    return manifest


def find_run_dir(model_path: Path) -> Path | None:
    """Locate the run directory (the folder that holds the manifest) of a saved model."""
    for parent in list(model_path.resolve().parents)[:3]:
        if (parent / MANIFEST_NAME).exists():
            return parent
    return None


def spec_from_manifest(manifest: dict[str, object]) -> AblationSpec:
    return AblationSpec.from_dict(manifest["profile"])  # type: ignore[arg-type]


def resolve_model_spec(model_path: Path, requested_profile: str | None) -> tuple[AblationSpec, dict[str, object] | None]:
    """Profile for a model: from its run manifest when present, else the requested/full profile."""
    run_dir = find_run_dir(model_path)
    if run_dir is None:
        return get_ablation_spec(requested_profile), None
    manifest = read_manifest(run_dir)
    spec = spec_from_manifest(manifest)
    if requested_profile is not None and requested_profile != spec.name:
        raise ValueError(f"Model was trained with profile '{spec.name}' but '{requested_profile}' was requested")
    return spec, manifest


def peak_memory_mb() -> float | None:
    """Peak resident memory of the current process in MiB."""
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return counters.PeakWorkingSetSize / (1024 * 1024)
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def check_model_action_space(model, spec: AblationSpec) -> None:
    size = int(model.action_space.n)
    if size != len(spec.active_actions):
        raise ValueError(
            f"Model action space has {size} actions but profile '{spec.name}' defines {len(spec.active_actions)}"
        )
