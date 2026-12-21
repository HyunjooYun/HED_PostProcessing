import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeModel:
    """Deterministic stand-in for an SB3 policy."""

    def __init__(self, n_actions: int):
        class _Space:
            n = n_actions

        self.action_space = _Space()
        self._n = n_actions
        self._calls = 0

    def predict(self, observation, deterministic=True):
        self._calls += 1
        return np.int64((self._calls * 3 + int(observation.sum() * 100)) % self._n), None


@pytest.fixture()
def synthetic_inputs(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    inputs = tmp_path / "inputs"
    for split in ("train", "val", "test"):
        for folder in ("images", "HED_map", "GT_map"):
            (inputs / folder / split).mkdir(parents=True)
        for index in range(3):
            sample_id = f"{split}_{index}"
            image = rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
            hed = (rng.random((48, 64)) * 255).astype(np.uint8)
            gt = ((rng.random((48, 64)) > 0.9) * 255).astype(np.uint8)
            Image.fromarray(image).save(inputs / "images" / split / f"{sample_id}.jpg")
            Image.fromarray(hed).save(inputs / "HED_map" / split / f"{sample_id}_edge.png")
            Image.fromarray(gt).save(inputs / "GT_map" / split / f"{sample_id}_gt.png")
    return inputs
