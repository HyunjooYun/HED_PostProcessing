from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
METHODS = ("HED-ODS", "HED-Otsu", "DQN", "PPO")
ODS_THRESHOLD = 0.55


class ProcessMemoryCountersEx(ctypes.Structure):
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
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int]:
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_process_memory_info = psapi.GetProcessMemoryInfo
    get_process_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    get_process_memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    if not get_process_memory_info(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "working_set_bytes": counters.WorkingSetSize,
        "peak_working_set_bytes": counters.PeakWorkingSetSize,
        "private_bytes": counters.PrivateUsage,
        "peak_private_bytes": counters.PeakPagefileUsage,
    }


def run_worker(method: str) -> dict[str, object]:
    import numpy as np
    import torch
    from stable_baselines3 import DQN, PPO

    from hed_rl.config import PostProcessConfig
    from hed_rl.data import InferenceDatasetIndex
    from hed_rl.env import HEDInferenceEnv
    from hed_rl.metrics import binarize
    from hed_rl.otsu import compute_otsu_threshold

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = InferenceDatasetIndex(ROOT / "inputs", "test")
    if len(dataset) != 200:
        raise RuntimeError(f"Expected 200 test images, found {len(dataset)}")
    samples = [dataset[index] for index in range(len(dataset))]
    threshold = ODS_THRESHOLD

    model = None
    env = None
    if method in {"DQN", "PPO"}:
        algorithm = DQN if method == "DQN" else PPO
        model_path = ROOT / "runs" / f"{method.lower()}_seed486_sqrt8" / f"{method.lower()}_final.zip"
        model = algorithm.load(str(model_path), device="cpu")
        env = HEDInferenceEnv(samples, PostProcessConfig())

    def infer(sample):
        if method == "HED-ODS":
            return binarize(sample.hed, threshold).astype(np.float32)
        if method == "HED-Otsu":
            return binarize(sample.hed, compute_otsu_threshold(sample.hed)).astype(np.float32)
        observation, _ = env.reset()
        truncated = False
        steps = 0
        while not truncated:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, _, truncated, _ = env.step(int(action))
            steps += 1
        if steps != 30 or env.processed_map is None:
            raise RuntimeError(f"Invalid {method} inference: steps={steps}")
        return env.processed_map

    for sample in samples[:5]:
        infer(sample)
    if env is not None:
        env.restart_sequence()

    prepared_memory = process_memory()
    sampled_peak_working_set = prepared_memory["working_set_bytes"]
    sampled_peak_private = prepared_memory["private_bytes"]
    for sample in samples:
        infer(sample)
        current = process_memory()
        sampled_peak_working_set = max(
            sampled_peak_working_set, current["working_set_bytes"]
        )
        sampled_peak_private = max(sampled_peak_private, current["private_bytes"])

    peak_memory = process_memory()
    mib = 1024 * 1024
    return {
        "method": method,
        "sample_count": len(samples),
        "warmup_images": 5,
        "rl_steps_per_image": 30 if method in {"DQN", "PPO"} else None,
        "device": "CPU",
        "peak_process_working_set_mib": round(peak_memory["peak_working_set_bytes"] / mib, 2),
        "peak_process_private_bytes_mib": round(peak_memory["peak_private_bytes"] / mib, 2),
        "inference_sampled_peak_working_set_mib": round(sampled_peak_working_set / mib, 2),
        "inference_sampled_peak_private_bytes_mib": round(sampled_peak_private / mib, 2),
        "peak_gpu_memory_mib": 0.0,
        "gpu_note": "Inference runs on CPU; no CUDA allocations are made by this process.",
        "measurement_note": "Windows process peak working set/private bytes cover process startup, data/model loading, warmup, and inference. Inference sampled peaks are current memory snapshots taken after each image.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=METHODS)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(ROOT))
        print(json.dumps(run_worker(args.worker)))
        return

    results = []
    for method in METHODS:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", method],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        results.append(result)
        print(json.dumps(result), flush=True)

    summary = {
        "scope": "CPU post-processing inference from precomputed HED maps; excludes HED network inference and output saving.",
        "dataset": "inputs test split",
        "isolation": "One fresh process per method; DQN and PPO checkpoints loaded on CPU.",
        "gpu_memory_interpretation": "Per-process GPU allocation. System-wide GPU usage is not attributed to these CPU inference runs.",
        "results": results,
    }
    (OUTPUT / "inference_memory_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    headers = [
        "method",
        "peak_process_working_set_mib",
        "peak_process_private_bytes_mib",
        "inference_sampled_peak_working_set_mib",
        "inference_sampled_peak_private_bytes_mib",
        "peak_gpu_memory_mib",
    ]
    with (OUTPUT / "inference_memory_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(headers) + "\n")
        for result in results:
            handle.write(",".join(str(result[key]) for key in headers) + "\n")


if __name__ == "__main__":
    main()
