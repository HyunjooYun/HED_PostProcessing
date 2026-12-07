from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import PIL
import stable_baselines3
import torch
from PIL import Image
from stable_baselines3 import DQN, PPO

ROOT = Path(__file__).resolve().parents[1]
HED_ROOT = ROOT.parent / "HED"
OUTPUT = ROOT / "runs" / "inference_timing_seed486"
REPEATS = 5
WARMUP_IMAGES = 5
ODS_THRESHOLD = 0.55
METHODS = ("HED-ODS", "HED-Otsu", "DQN", "PPO")

sys.path.insert(0, str(ROOT))

from hed_rl.config import PostProcessConfig
from hed_rl.data import InferenceSample
from hed_rl.env import HEDInferenceEnv
from hed_rl.metrics import binarize
from hed_rl.otsu import compute_otsu_threshold


class SingleSampleDataset:
    def __init__(self) -> None:
        self.sample: InferenceSample | None = None

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> InferenceSample:
        if index != 0 or self.sample is None:
            raise IndexError(index)
        return self.sample


def load_hed_model():
    source = HED_ROOT / "src" / "hed_edge_detection" / "caffe_backend.py"
    prototxt = HED_ROOT / "checkpoints" / "deploy.prototxt"
    caffemodel = HED_ROOT / "checkpoints" / "hed_pretrained_bsds.caffemodel"
    for path in (source, prototxt, caffemodel):
        if not path.is_file():
            raise FileNotFoundError(f"Required HED asset not found: {path}")

    spec = importlib.util.spec_from_file_location("hed_caffe_backend", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load HED backend from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.HEDCaffe(prototxt, caffemodel), caffemodel


def run_policy(model, env: HEDInferenceEnv) -> np.ndarray:
    observation, _ = env.reset()
    truncated = False
    steps = 0
    while not truncated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, _, truncated, _ = env.step(int(action))
        steps += 1
    if env.processed_map is None or steps != 30:
        raise RuntimeError(f"Invalid policy inference: steps={steps}")
    return env.processed_map.copy()


def main() -> None:
    inputs = ROOT / "inputs"
    image_paths = sorted((inputs / "images" / "test").glob("*.jpg"))
    if len(image_paths) != 200:
        raise RuntimeError(f"Expected 200 test images, found {len(image_paths)}")
    for image_path in image_paths:
        cached_map = inputs / "HED_map" / "test" / f"{image_path.stem}_edge.png"
        if not cached_map.is_file():
            raise FileNotFoundError(f"Cached HED map missing for {image_path.stem}: {cached_map}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(32)
    hed_model, caffemodel_path = load_hed_model()
    models = {
        "DQN": DQN.load(str(ROOT / "runs" / "dqn_seed486_sqrt8" / "dqn_final.zip"), device="cpu"),
        "PPO": PPO.load(str(ROOT / "runs" / "ppo_seed486_sqrt8" / "ppo_final.zip"), device="cpu"),
    }
    datasets = {name: SingleSampleDataset() for name in models}
    envs = {
        name: HEDInferenceEnv(dataset, PostProcessConfig())
        for name, dataset in datasets.items()
    }

    def run(method: str, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Unable to read input image: {image_path}")
        hed_map = hed_model.predict(image_bgr)["fused"]
        hed_map_u8 = np.clip(hed_map * 255.0, 0, 255).astype(np.uint8)
        hed_map = hed_map_u8.astype(np.float32) / 255.0

        if method == "HED-ODS":
            output = binarize(hed_map, ODS_THRESHOLD).astype(np.float32)
        elif method == "HED-Otsu":
            output = binarize(hed_map, compute_otsu_threshold(hed_map)).astype(np.float32)
        else:
            dataset = datasets[method]
            dataset.sample = InferenceSample(
                sample_id=image_path.stem,
                image=image_bgr,
                hed=hed_map,
            )
            output = run_policy(models[method], envs[method])
        return output, hed_map_u8

    for image_path in image_paths[:WARMUP_IMAGES]:
        for method in METHODS:
            run(method, image_path)

    durations = {method: [[] for _ in range(REPEATS)] for method in METHODS}
    outputs: dict[str, list[np.ndarray | None]] = {
        method: [None] * len(image_paths) for method in METHODS
    }
    reference_hed: list[np.ndarray | None] = [None] * len(image_paths)
    validated_hed = [False] * len(image_paths)

    for repeat in range(REPEATS):
        for index, image_path in enumerate(image_paths):
            for offset in range(len(METHODS)):
                method = METHODS[(repeat + index + offset) % len(METHODS)]
                started = time.perf_counter_ns()
                binary, hed_map_u8 = run(method, image_path)
                elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
                durations[method][repeat].append(elapsed_ms)

                if reference_hed[index] is None:
                    reference_hed[index] = hed_map_u8
                elif not np.array_equal(reference_hed[index], hed_map_u8):
                    raise RuntimeError(f"HED output changed between runs: {image_path.stem}")

                if repeat == 0 and not validated_hed[index]:
                    cached_path = inputs / "HED_map" / "test" / f"{image_path.stem}_edge.png"
                    with Image.open(cached_path) as cached_image:
                        cached = np.asarray(cached_image.convert("L"), dtype=np.uint8)
                    if np.max(np.abs(hed_map_u8.astype(np.int16) - cached.astype(np.int16))) > 1:
                        raise RuntimeError(f"Generated HED map differs from cached map: {image_path.stem}")
                    validated_hed[index] = True

                binary_bool = binary.astype(bool)
                if repeat == 0:
                    outputs[method][index] = binary_bool
                elif not np.array_equal(binary_bool, outputs[method][index]):
                    raise RuntimeError(f"{method} output changed in repeat {repeat + 1}: {image_path.stem}")

            if (index + 1) % 50 == 0:
                print(f"Repeat {repeat + 1}/{REPEATS}: {index + 1}/200", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    timings_path = OUTPUT / "end_to_end_timings.csv"
    with timings_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["repeat", "sample_id", *[f"{method}_ms" for method in METHODS]])
        for repeat in range(REPEATS):
            for index, image_path in enumerate(image_paths):
                writer.writerow([
                    repeat + 1,
                    image_path.stem,
                    *[durations[method][repeat][index] for method in METHODS],
                ])

    summary = {
        "scope": "Input image file read, HED Caffe inference, HED score-map conversion to 8-bit confidence, and method-specific post-processing to a binary map. Excludes model loading, output saving, and GT evaluation.",
        "dataset": "inputs/images/test",
        "sample_count": len(image_paths),
        "repeats": REPEATS,
        "warmup_images_per_method": WARMUP_IMAGES,
        "method_order": "rotated per image and repeat",
        "device": "CPU",
        "opencv_threads": cv2.getNumThreads(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "python": sys.version,
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "hed_backend": str(HED_ROOT / "src" / "hed_edge_detection" / "caffe_backend.py"),
        "hed_prototxt": str(HED_ROOT / "checkpoints" / "deploy.prototxt"),
        "hed_caffemodel": str(caffemodel_path),
        "hed_caffemodel_sha256": hashlib.sha256(caffemodel_path.read_bytes()).hexdigest(),
        "checkpoints": {
            "DQN": "runs\\dqn_seed486_sqrt8\\dqn_final.zip",
            "PPO": "runs\\ppo_seed486_sqrt8\\ppo_final.zip",
        },
        "ods_threshold": ODS_THRESHOLD,
        "hed_map_validation": "All generated HED maps match the cached 8-bit maps within 1 intensity level; all repeated HED outputs are identical.",
        "policy_validation": "DQN and PPO each execute exactly 30 steps per image; repeated outputs are identical.",
        "results_ms": {
            method: {
                "mean": float(np.mean(np.mean(values, axis=0))),
                "image_std_population_ddof_0": float(np.std(np.mean(values, axis=0))),
                "repeat_means": [float(x) for x in np.mean(values, axis=1)],
                "repeat_mean_std_population_ddof_0": float(np.std(np.mean(values, axis=1))),
            }
            for method, values in durations.items()
        },
    }
    summary_path = OUTPUT / "end_to_end_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
