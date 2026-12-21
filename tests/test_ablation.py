import json
import sys

import numpy as np
import pytest
from PIL import ImageFilter

from conftest import FakeModel
from hed_rl import postprocess
from hed_rl.config import (
    ABLATION_PROFILES,
    AblationSpec,
    ParameterState,
    PostProcessConfig,
    get_ablation_spec,
)
from hed_rl.data import DatasetIndex, InferenceDatasetIndex
from hed_rl.env import HEDEdgeEnv, HEDInferenceEnv
from hed_rl.evaluation import FixedStepValidator
from hed_rl.features import compute_observation_features
from hed_rl.inference import run_policy_inference, save_inference_outputs
from hed_rl.manifest import atomic_write_json, check_model_action_space, read_manifest, resolve_model_spec
from hed_rl.metrics import binarize
from hed_rl.postprocess import apply_action, build_actions, run_postprocess

EXPECTED = {
    "full": (True, True, True, 9),
    "threshold_only": (False, False, False, 3),
    "no_blur": (False, True, True, 7),
    "no_morphology": (True, False, True, 7),
    "no_nms": (True, True, False, 7),
}


def legacy_run_postprocess(hed_map, params):
    """Pre-ablation implementation, kept to prove the full profile is unchanged."""
    blurred = postprocess._from_pil(postprocess._to_pil(hed_map).filter(ImageFilter.GaussianBlur(radius=params.blur_sigma)))
    binary = binarize(blurred, params.threshold).astype(np.float32)
    kernel_size = max(3, params.morphology_radius * 2 + 1)
    dilated = postprocess._from_pil(postprocess._to_pil(binary).filter(ImageFilter.MaxFilter(size=kernel_size)))
    closed = postprocess._from_pil(postprocess._to_pil(dilated).filter(ImageFilter.MinFilter(size=kernel_size)))
    thinned = postprocess._non_max_suppression_like(closed, params.nms_strength)
    return binarize(thinned, 0.5).astype(np.float32)


def random_params(rng):
    return ParameterState(
        threshold=float(rng.uniform(0.1, 0.9)),
        blur_sigma=float(rng.uniform(0.2, 3.0)),
        morphology_radius=int(rng.integers(1, 8)),
        nms_strength=float(rng.uniform(0.2, 1.0)),
    ).clip()


def test_profile_registry_matches_design_table():
    assert set(ABLATION_PROFILES) == set(EXPECTED)
    for name, (blur, morphology, nms, n_actions) in EXPECTED.items():
        spec = get_ablation_spec(name)
        assert (spec.use_blur, spec.use_morphology, spec.use_nms) == (blur, morphology, nms)
        assert len(build_actions(spec)) == n_actions
        assert spec.active_actions[-1] == "noop"
        assert spec.active_actions.count("noop") == 1
    assert get_ablation_spec("no_blur").active_actions == (
        "threshold_up", "threshold_down", "morphology_up", "morphology_down", "nms_up", "nms_down", "noop",
    )
    assert get_ablation_spec("threshold_only").active_actions == ("threshold_up", "threshold_down", "noop")
    with pytest.raises(ValueError):
        get_ablation_spec("no_threshold")


def test_full_profile_matches_legacy_pipeline():
    rng = np.random.default_rng(1)
    hed = rng.random((40, 56)).astype(np.float32)
    for _ in range(10):
        params = random_params(rng)
        assert np.array_equal(run_postprocess(hed, params), legacy_run_postprocess(hed, params))
        assert np.array_equal(run_postprocess(hed, params, get_ablation_spec("full")), legacy_run_postprocess(hed, params))


@pytest.mark.parametrize("profile", sorted(EXPECTED))
def test_bypassed_stages_are_not_called(profile, monkeypatch):
    spec = get_ablation_spec(profile)

    def forbid(name):
        def raiser(*args, **kwargs):
            raise AssertionError(f"{name} must not run")

        return raiser

    if not spec.use_blur:
        monkeypatch.setattr(postprocess.ImageFilter, "GaussianBlur", forbid("GaussianBlur"))
    if not spec.use_morphology:
        monkeypatch.setattr(postprocess.ImageFilter, "MaxFilter", forbid("MaxFilter"))
        monkeypatch.setattr(postprocess.ImageFilter, "MinFilter", forbid("MinFilter"))
    if not spec.use_nms:
        monkeypatch.setattr(postprocess, "_non_max_suppression_like", forbid("nms"))
    hed = np.random.default_rng(2).random((32, 48)).astype(np.float32)
    output = run_postprocess(hed, ParameterState().clip(), spec)
    assert output.shape == hed.shape and output.dtype == np.float32


def test_threshold_only_is_plain_threshold():
    hed = np.random.default_rng(3).random((32, 48)).astype(np.float32)
    params = ParameterState(threshold=0.65).clip()
    expected = binarize(hed, 0.65).astype(np.float32)
    assert np.array_equal(run_postprocess(hed, params, get_ablation_spec("threshold_only")), expected)


@pytest.mark.parametrize("profile", sorted(EXPECTED))
def test_observation_shape_range_and_masking(profile):
    spec = get_ablation_spec(profile)
    rng = np.random.default_rng(4)
    hed = rng.random((32, 48)).astype(np.float32)
    for _ in range(5):
        params = random_params(rng)
        processed = run_postprocess(hed, params, spec)
        observation = compute_observation_features(hed, processed, params, 0.5, spec)
        assert observation.shape == (10,) and observation.dtype == np.float32
        assert observation.min() >= 0.0 and observation.max() <= 1.0
        for active, value in zip(spec.active_params, observation[6:]):
            if not active:
                assert value == 0.0


def test_apply_action_rejects_inactive_actions():
    config = PostProcessConfig()
    state = ParameterState().clip()
    with pytest.raises(ValueError):
        apply_action(state, "blur_up", config, get_ablation_spec("no_blur"))
    assert apply_action(state, "threshold_up", config, get_ablation_spec("no_blur")).threshold == pytest.approx(0.55)


@pytest.mark.parametrize("profile", sorted(EXPECTED))
def test_train_and_inference_envs_share_action_semantics(profile, synthetic_inputs):
    spec = get_ablation_spec(profile)
    config = PostProcessConfig()
    train_env = HEDEdgeEnv(DatasetIndex(synthetic_inputs, "train"), config, ablation=spec)
    infer_env = HEDInferenceEnv(InferenceDatasetIndex(synthetic_inputs, "train"), config, ablation=spec)
    assert train_env.action_space.n == infer_env.action_space.n == len(spec.active_actions)
    for action in range(train_env.action_space.n):
        train_env.restart_sequence()
        train_env.reset()
        infer_env.restart_sequence()
        infer_env.reset()
        _, _, _, _, train_info = train_env.step(action)
        _, _, _, _, infer_info = infer_env.step(action)
        assert train_info["action_name"] == infer_info["action_name"] == spec.active_actions[action]
        assert train_info["profile"] == infer_info["profile"] == profile
        assert train_info["params"] == infer_info["params"]


def test_manifest_roundtrip_and_mismatch(tmp_path):
    spec = get_ablation_spec("no_nms")
    atomic_write_json(tmp_path / "run_manifest.json", {"profile": spec.to_dict(), "algorithm": "dqn", "status": "trained"})
    (tmp_path / "best_model").mkdir()
    model_path = tmp_path / "best_model" / "best_model.zip"
    model_path.write_bytes(b"")
    resolved, manifest = resolve_model_spec(model_path, None)
    assert resolved == spec and manifest["algorithm"] == "dqn"
    assert read_manifest(tmp_path)["profile"]["active_actions"] == list(spec.active_actions)

    with pytest.raises(ValueError):
        resolve_model_spec(model_path, "full")
    with pytest.raises(ValueError):
        check_model_action_space(FakeModel(9), spec)
    check_model_action_space(FakeModel(7), spec)

    broken = spec.to_dict()
    broken["active_actions"] = ["threshold_up", "noop"]
    with pytest.raises(ValueError):
        AblationSpec.from_dict(broken)


@pytest.mark.parametrize("profile", ["full", "threshold_only"])
def test_inference_is_gt_free_fixed_30_steps_and_deterministic(profile, synthetic_inputs, tmp_path):
    spec = get_ablation_spec(profile)
    config = PostProcessConfig()
    accesses: list[str] = []
    state = {"active": False}

    def hook(event, args):
        if state["active"] and event in {"open", "os.listdir", "os.scandir", "os.stat"} and args and "gt_map" in str(args[0]).lower():
            accesses.append(f"{event}: {args[0]}")

    sys.addaudithook(hook)
    state["active"] = True
    try:
        first = run_policy_inference(FakeModel(len(spec.active_actions)), InferenceDatasetIndex(synthetic_inputs, "test"), config, ablation=spec)
        second = run_policy_inference(FakeModel(len(spec.active_actions)), InferenceDatasetIndex(synthetic_inputs, "test"), config, ablation=spec)
    finally:
        state["active"] = False
    assert accesses == []
    assert all(result.steps == 30 and len(result.action_names) == 30 for result in first)
    for a, b in zip(first, second):
        assert np.array_equal(a.processed, b.processed) and a.params_history == b.params_history
    save_inference_outputs(first, tmp_path / "out", {"profile": profile})
    assert json.loads((tmp_path / "out" / "inference_manifest.json").read_text())["steps"] == [30]


def test_fixed_step_validator_runs_full_rollout(synthetic_inputs):
    spec = get_ablation_spec("no_blur")
    validator = FixedStepValidator(synthetic_inputs, "val", PostProcessConfig(), spec)
    summary = validator.evaluate(FakeModel(len(spec.active_actions)))
    assert 0.0 <= summary["val_bf1_mean"] <= 1.0
    assert len(validator) == 3
