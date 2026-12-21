from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ParameterState:
    threshold: float = 0.5
    blur_sigma: float = 1.0
    morphology_radius: int = 1
    nms_strength: float = 0.5

    def clip(self) -> "ParameterState":
        self.threshold = min(max(self.threshold, 0.05), 1.0)
        self.blur_sigma = min(max(self.blur_sigma, 0.2), 3.0)
        self.morphology_radius = int(min(max(self.morphology_radius, 1), 7))
        self.nms_strength = min(max(self.nms_strength, 0.2), 1.0)
        return self

    def to_vector(self) -> list[float]:
        return [
            self.threshold,
            self.blur_sigma,
            float(self.morphology_radius),
            self.nms_strength,
        ]

    def to_dict(self) -> dict[str, float | int]:
        return {
            "threshold": self.threshold,
            "blur_sigma": self.blur_sigma,
            "morphology_radius": self.morphology_radius,
            "nms_strength": self.nms_strength,
        }


ALL_ACTIONS: tuple[str, ...] = (
    "threshold_up",
    "threshold_down",
    "blur_up",
    "blur_down",
    "morphology_up",
    "morphology_down",
    "nms_up",
    "nms_down",
    "noop",
)


@dataclass(frozen=True, slots=True)
class AblationSpec:
    """Which post-processing stages are active. Threshold is always active."""

    name: str = "full"
    use_blur: bool = True
    use_morphology: bool = True
    use_nms: bool = True
    active_actions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.active_actions:
            object.__setattr__(self, "active_actions", derive_active_actions(self.use_blur, self.use_morphology, self.use_nms))

    @property
    def active_params(self) -> tuple[bool, bool, bool, bool]:
        """Activity of (threshold, blur_sigma, morphology_radius, nms_strength)."""
        return (True, self.use_blur, self.use_morphology, self.use_nms)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "use_blur": self.use_blur,
            "use_morphology": self.use_morphology,
            "use_nms": self.use_nms,
            "active_actions": list(self.active_actions),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "AblationSpec":
        spec = get_ablation_spec(str(payload["name"]))
        stored = tuple(payload.get("active_actions", spec.active_actions))  # type: ignore[arg-type]
        if stored != spec.active_actions:
            raise ValueError(f"Manifest actions {list(stored)} do not match profile '{spec.name}' {list(spec.active_actions)}")
        return spec


def derive_active_actions(use_blur: bool, use_morphology: bool, use_nms: bool) -> tuple[str, ...]:
    enabled = {"threshold": True, "blur": use_blur, "morphology": use_morphology, "nms": use_nms, "noop": True}
    return tuple(action for action in ALL_ACTIONS if enabled[action.rsplit("_", 1)[0]])


ABLATION_PROFILES: dict[str, AblationSpec] = {
    "full": AblationSpec("full", True, True, True),
    "threshold_only": AblationSpec("threshold_only", False, False, False),
    "no_blur": AblationSpec("no_blur", False, True, True),
    "no_morphology": AblationSpec("no_morphology", True, False, True),
    "no_nms": AblationSpec("no_nms", True, True, False),
}
FULL_PROFILE = ABLATION_PROFILES["full"]


def get_ablation_spec(name: str | AblationSpec | None) -> AblationSpec:
    if name is None:
        return FULL_PROFILE
    if isinstance(name, AblationSpec):
        return name
    if name not in ABLATION_PROFILES:
        raise ValueError(f"Unknown ablation profile '{name}'. Choose from {sorted(ABLATION_PROFILES)}")
    return ABLATION_PROFILES[name]


@dataclass(slots=True)
class PostProcessConfig:
    threshold_step: float = 0.05
    blur_step: float = 0.2
    morphology_step: int = 1
    nms_step: float = 0.1
    boundary_tolerance: float = math.sqrt(8.0)
    max_episode_steps: int = 30


@dataclass(slots=True)
class ExperimentConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    inputs_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "inputs")
    runs_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "runs")
    seed: int = 42
    train_timesteps: int = 200_000
    eval_episodes: int = 200
    cycle_images: bool = True
    image_splits: tuple[str, ...] = ("train", "val", "test")

    def ensure_directories(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)