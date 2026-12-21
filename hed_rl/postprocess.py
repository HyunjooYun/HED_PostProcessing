from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image, ImageFilter

from .config import ALL_ACTIONS, FULL_PROFILE, AblationSpec, ParameterState, PostProcessConfig
from .metrics import binarize


ACTIONS: tuple[str, ...] = ALL_ACTIONS


def build_actions(spec: AblationSpec = FULL_PROFILE) -> tuple[str, ...]:
    """Action list for a profile; actions of bypassed stages are removed, not remapped to noop."""
    return tuple(spec.active_actions)


def apply_action(
    state: ParameterState,
    action_name: str,
    config: PostProcessConfig,
    spec: AblationSpec = FULL_PROFILE,
) -> ParameterState:
    if action_name not in spec.active_actions:
        raise ValueError(f"Action '{action_name}' is not available in profile '{spec.name}'")
    next_state = replace(state)
    if action_name == "threshold_up":
        next_state.threshold += config.threshold_step
    elif action_name == "threshold_down":
        next_state.threshold -= config.threshold_step
    elif action_name == "blur_up":
        next_state.blur_sigma += config.blur_step
    elif action_name == "blur_down":
        next_state.blur_sigma -= config.blur_step
    elif action_name == "morphology_up":
        next_state.morphology_radius += config.morphology_step
    elif action_name == "morphology_down":
        next_state.morphology_radius -= config.morphology_step
    elif action_name == "nms_up":
        next_state.nms_strength += config.nms_step
    elif action_name == "nms_down":
        next_state.nms_strength -= config.nms_step
    return next_state.clip()


def _to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8), mode="L")


def _from_pil(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.float32) / 255.0


def _non_max_suppression_like(binary_map: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.2:
        return binary_map
    radius = max(1, int(round(strength * 2)))
    padded = np.pad(binary_map, radius, mode="edge")
    height, width = binary_map.shape
    local_sum = np.zeros_like(binary_map)
    for row_offset in range(2 * radius + 1):
        for col_offset in range(2 * radius + 1):
            local_sum += padded[row_offset : row_offset + height, col_offset : col_offset + width]
    keep_threshold = max(1.0, local_sum.max() * 0.15)
    return np.where(local_sum >= keep_threshold, binary_map, 0.0).astype(np.float32)


def run_postprocess(hed_map: np.ndarray, params: ParameterState, spec: AblationSpec = FULL_PROFILE) -> np.ndarray:
    smoothed = hed_map
    if spec.use_blur:
        smoothed = _from_pil(_to_pil(hed_map).filter(ImageFilter.GaussianBlur(radius=params.blur_sigma)))
    binary = binarize(smoothed, params.threshold).astype(np.float32)
    result = binary
    if spec.use_morphology:
        kernel_size = max(3, params.morphology_radius * 2 + 1)
        dilated = _from_pil(_to_pil(binary).filter(ImageFilter.MaxFilter(size=kernel_size)))
        result = _from_pil(_to_pil(dilated).filter(ImageFilter.MinFilter(size=kernel_size)))
    if spec.use_nms:
        result = _non_max_suppression_like(result, params.nms_strength)
    return binarize(result, 0.5).astype(np.float32)