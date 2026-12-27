"""Aggregate ablation runs: seed/image aggregation, paired tests vs. Full, tables, figures and a Korean report.

Input layout (written by ``main.py evaluate-model --run-dir``)::

    <runs-dir>/<profile>/<algorithm>/seed_<seed>/{run_manifest.json, eval_test/test_rows.csv,
        eval_test/test_summary.json, infer_test/actions_trace.json, csv_logs/eval_compare_metrics.csv}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from paired_statistical_tests import holm, paired_stats  # noqa: E402

PROFILE_ORDER = ["full", "threshold_only", "no_blur", "no_morphology", "no_nms"]
PROFILE_LABELS = {
    "full": "A0 Full",
    "threshold_only": "A1 Threshold only",
    "no_blur": "A2 Without Blur",
    "no_morphology": "A3 Without Morphology",
    "no_nms": "A4 Without NMS",
}
ALGORITHMS = ["dqn", "ppo"]
PRIMARY = "boundary_f1"
METRICS = ["boundary_f1", "iou", "f1", "precision", "recall"]
METRIC_LABELS = {"boundary_f1": "Boundary F1", "iou": "IoU", "f1": "Pixel F1", "precision": "Precision", "recall": "Recall"}
ALL_ACTIONS = ["threshold_up", "threshold_down", "blur_up", "blur_down", "morphology_up", "morphology_down", "nms_up", "nms_down", "noop"]
PARAMS = ["threshold", "blur_sigma", "morphology_radius", "nms_strength"]
ACTIVE_PARAMS = {
    "full": set(PARAMS),
    "threshold_only": {"threshold"},
    "no_blur": {"threshold", "morphology_radius", "nms_strength"},
    "no_morphology": {"threshold", "blur_sigma", "nms_strength"},
    "no_nms": {"threshold", "blur_sigma", "morphology_radius"},
}
COLORS = {"full": "#1f77b4", "threshold_only": "#7f7f7f", "no_blur": "#2ca02c", "no_morphology": "#ff7f0e", "no_nms": "#d62728"}


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def ordered(values, order):
    present = set(values)
    return [item for item in order if item in present]


def load_runs(runs_dir: Path, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-image long table, per-run table)."""
    image_frames: list[pd.DataFrame] = []
    run_rows: list[dict[str, object]] = []
    for rows_path in sorted(runs_dir.glob(f"*/*/seed_*/eval_{split}/{split}_rows.csv")):
        run_dir = rows_path.parent.parent
        profile, algorithm, seed_name = run_dir.parent.parent.name, run_dir.parent.name, run_dir.name
        seed = int(seed_name.split("_", 1)[1])
        frame = pd.read_csv(rows_path, dtype={"sample_id": str})
        frame.insert(0, "seed", seed)
        frame.insert(0, "algorithm", algorithm)
        frame.insert(0, "profile", profile)
        image_frames.append(frame)

        summary = json.loads((rows_path.parent / f"{split}_summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        efficiency = summary.get("efficiency", {})
        best = manifest.get("best_checkpoint") or {}
        row: dict[str, object] = {
            "profile": profile,
            "algorithm": algorithm,
            "seed": seed,
            **{metric: float(frame[metric].mean()) for metric in METRICS},
            "steps": float(frame["steps"].mean()),
            "loop_ms": efficiency.get("loop_ms_per_image_mean"),
            "postprocess_ms": efficiency.get("postprocess_ms_per_image_mean"),
            "throughput_ips": efficiency.get("throughput_images_per_second"),
            "peak_memory_mb": efficiency.get("peak_memory_mb"),
            "train_hours": (manifest.get("train_elapsed_seconds") or float("nan")) / 3600.0,
            "actual_timesteps": manifest.get("actual_timesteps"),
            "best_timestep": best.get("timestep"),
            "val_bf1_best": best.get("val_bf1_mean"),
            "git_commit": (manifest.get("git") or {}).get("commit"),
        }
        trace_path = run_dir / f"infer_{split}" / "actions_trace.json"
        if trace_path.exists():
            names = [a for episode in json.loads(trace_path.read_text(encoding="utf-8")).values() for a in episode]
            counts = pd.Series(names).value_counts()
            total = float(counts.sum())
            for action in ALL_ACTIONS:
                row[f"action_{action}"] = float(counts.get(action, 0.0)) / total if total else float("nan")
        for name in PARAMS:
            row[f"{name}_final"] = float(frame[f"{name}_final"].mean())
        row["threshold_unchanged"] = float((frame["threshold_final"] == frame["threshold_initial"]).mean())
        run_rows.append(row)
    if not image_frames:
        raise FileNotFoundError(f"No evaluated runs found under {runs_dir}")
    return pd.concat(image_frames, ignore_index=True), pd.DataFrame(run_rows)


def seed_mean_per_image(per_image: pd.DataFrame) -> pd.DataFrame:
    """Average the seeds first, giving one score per image for each profile and algorithm."""
    return per_image.groupby(["algorithm", "profile", "sample_id"], as_index=False)[METRICS].mean()


def compare_to_full(
    seed_mean: pd.DataFrame,
    metric: str,
    n_boot: int = 10_000,
    random_seed: int = 0,
    baseline: str = "full",
) -> pd.DataFrame:
    """Paired comparison of every other profile against ``baseline``; Holm correction per algorithm."""
    rng = np.random.default_rng(random_seed)
    results: list[dict[str, object]] = []
    for algorithm in ordered(seed_mean["algorithm"], ALGORITHMS):
        block = seed_mean[seed_mean["algorithm"] == algorithm]
        reference = block[block["profile"] == baseline].set_index("sample_id")[metric].sort_index()
        group: list[dict[str, object]] = []
        for profile in ordered(block["profile"], PROFILE_ORDER):
            if profile == baseline:
                continue
            other = block[block["profile"] == profile].set_index("sample_id")[metric].sort_index()
            if not other.index.equals(reference.index):
                raise ValueError(f"{algorithm}/{profile}: image set differs from {baseline}")
            row: dict[str, object] = {"algorithm": algorithm, "profile": profile, "metric": metric}
            row.update(paired_stats(reference.to_numpy(dtype=float), other.to_numpy(dtype=float), rng, n_boot))
            group.append(row)
        for row, adjusted in zip(group, holm([float(r["wilcoxon_p"]) for r in group])):
            row["wilcoxon_p_holm"] = adjusted
        results.extend(group)
    return pd.DataFrame(results)


def summarize_profiles(run_table: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seed-level means for every profile and algorithm."""
    columns = METRICS + ["loop_ms", "postprocess_ms", "throughput_ips", "peak_memory_mb", "train_hours"]
    table = run_table.copy()
    table[columns] = table[columns].astype(float)
    grouped = table.groupby(["algorithm", "profile"])
    mean = grouped[columns].mean()
    std = grouped[columns].std(ddof=0)
    out = mean.join(std, rsuffix="_std").join(grouped.size().rename("n_seeds")).reset_index()
    out["order"] = out["profile"].map(PROFILE_ORDER.index)
    out["alg_order"] = out["algorithm"].map(ALGORITHMS.index)
    return out.sort_values(["alg_order", "order"]).drop(columns=["order", "alg_order"]).reset_index(drop=True)


def fmt(value: object, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return f"{float(value):.{digits}f}"


def fmt_p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def short_label(profile: str) -> str:
    return PROFILE_LABELS[profile].split(" ", 1)[1]


def plot_seed_variability(run_table: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, len(ALGORITHMS), figsize=(11, 4), sharey=True)
    for axis, algorithm in zip(np.atleast_1d(axes), ALGORITHMS):
        block = run_table[run_table["algorithm"] == algorithm]
        profiles = ordered(block["profile"], PROFILE_ORDER)
        for index, profile in enumerate(profiles):
            values = block[block["profile"] == profile][PRIMARY].to_numpy()
            axis.bar(index, values.mean(), yerr=values.std(), color=COLORS[profile], alpha=0.6, capsize=4)
            axis.scatter(np.full(len(values), index) + np.linspace(-0.12, 0.12, len(values)), values, color="black", s=14, zorder=3)
        axis.set_xticks(range(len(profiles)))
        axis.set_xticklabels([short_label(p) for p in profiles], rotation=25, ha="right")
        axis.set_title(algorithm.upper())
        axis.set_ylabel("Test boundary F1 (seed mean ± std)")
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_tradeoff(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    markers = {"dqn": "o", "ppo": "s"}
    panels = ((axes[0], "loop_ms", "30-step policy loop latency (ms/image)"), (axes[1], "postprocess_ms", "post-processing latency (ms/image)"))
    for _, row in summary.iterrows():
        for axis, key, label in panels:
            if pd.isna(row[key]):
                continue
            axis.errorbar(row[key], row[PRIMARY], xerr=row[f"{key}_std"], yerr=row[f"{PRIMARY}_std"], fmt=markers[row["algorithm"]], color=COLORS[row["profile"]], capsize=3)
            axis.annotate(f"{row['algorithm'].upper()} {short_label(row['profile'])}", (row[key], row[PRIMARY]), fontsize=6, xytext=(4, 4), textcoords="offset points")
            axis.set_xlabel(label)
            axis.set_ylabel("Test boundary F1")
            axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_image_differences(seed_mean: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(len(ALGORITHMS), 1, figsize=(9, 4.5 * len(ALGORITHMS)), squeeze=False)
    for axis, algorithm in zip(axes[:, 0], ALGORITHMS):
        block = seed_mean[seed_mean["algorithm"] == algorithm]
        if block.empty:
            continue
        reference = block[block["profile"] == "full"].set_index("sample_id")[PRIMARY].sort_index()
        data, labels = [], []
        for profile in ordered(block["profile"], PROFILE_ORDER[1:]):
            other = block[block["profile"] == profile].set_index("sample_id")[PRIMARY].sort_index()
            data.append((other - reference).to_numpy())
            labels.append(short_label(profile))
        axis.violinplot(data, showmeans=True, showextrema=False)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(range(1, len(labels) + 1))
        axis.set_xticklabels(labels)
        axis.set_ylabel("Δ boundary F1 (ablation − Full), per image")
        axis.set_title(f"{algorithm.upper()}: per-image paired difference vs. Full")
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_validation_curves(runs_dir: Path, path: Path) -> bool:
    figure, axes = plt.subplots(1, len(ALGORITHMS), figsize=(11, 4), sharey=True)
    plotted = False
    for axis, algorithm in zip(np.atleast_1d(axes), ALGORITHMS):
        for profile in PROFILE_ORDER:
            curves = []
            for csv_path in sorted(runs_dir.glob(f"{profile}/{algorithm}/seed_*/csv_logs/eval_compare_metrics.csv")):
                frame = pd.read_csv(csv_path)
                if "val_bf1_mean" in frame:
                    curves.append(frame.set_index("timestep")["val_bf1_mean"])
            if not curves:
                continue
            table = pd.concat(curves, axis=1)
            axis.plot(table.index, table.mean(axis=1), color=COLORS[profile], label=PROFILE_LABELS[profile])
            axis.fill_between(table.index, table.min(axis=1), table.max(axis=1), color=COLORS[profile], alpha=0.12)
            plotted = True
        axis.set_title(f"{algorithm.upper()} validation (seed mean, min-max band)")
        axis.set_xlabel("timestep")
        axis.set_ylabel("Validation boundary F1")
        axis.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return plotted


def plot_action_frequencies(run_table: pd.DataFrame, path: Path) -> bool:
    columns = [f"action_{a}" for a in ALL_ACTIONS]
    if columns[0] not in run_table:
        return False
    figure, axes = plt.subplots(1, len(ALGORITHMS), figsize=(13, 4), sharey=True)
    for axis, algorithm in zip(np.atleast_1d(axes), ALGORITHMS):
        block = run_table[run_table["algorithm"] == algorithm].groupby("profile")[columns].mean()
        block = block.reindex(ordered(block.index, PROFILE_ORDER))
        values = block.to_numpy(dtype=float)
        axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(ALL_ACTIONS)))
        axis.set_xticklabels(ALL_ACTIONS, rotation=60, ha="right", fontsize=7)
        axis.set_yticks(range(len(block)))
        axis.set_yticklabels([short_label(p) for p in block.index], fontsize=8)
        for (row, col), value in np.ndenumerate(values):
            if not np.isnan(value):
                axis.text(col, row, f"{value:.2f}", ha="center", va="center", color="white" if value < 0.6 else "black", fontsize=6)
        axis.set_title(f"{algorithm.upper()} action frequency (test, 30 steps)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def representative_cases(per_image: pd.DataFrame, runs_dir: Path, inputs_dir: Path, output_dir: Path, split: str = "test") -> list[Path]:
    """For each algorithm: per ablation the image where it helps most and hurts most vs. Full (one common seed)."""
    paths: list[Path] = []
    for algorithm in ALGORITHMS:
        block = per_image[per_image["algorithm"] == algorithm]
        if block.empty or "full" not in set(block["profile"]):
            continue
        seeds = sorted(set.intersection(*[set(block[block["profile"] == p]["seed"]) for p in block["profile"].unique()]))
        if not seeds:
            continue
        seed = 42 if 42 in seeds else seeds[0]
        block = block[block["seed"] == seed]
        reference = block[block["profile"] == "full"].set_index("sample_id")[PRIMARY].sort_index()
        cases: list[tuple[str, str, str, float]] = []
        for profile in ordered(block["profile"], PROFILE_ORDER[1:]):
            diff = block[block["profile"] == profile].set_index("sample_id")[PRIMARY].sort_index() - reference
            cases.append((profile, "ablation better", str(diff.idxmax()), float(diff.max())))
            cases.append((profile, "ablation worse", str(diff.idxmin()), float(diff.min())))
        figure, axes = plt.subplots(len(cases), 5, figsize=(15, 2.6 * len(cases)), squeeze=False)
        for row, (profile, kind, sample_id, diff) in enumerate(cases):
            edge_dir = lambda name: runs_dir / name / algorithm / f"seed_{seed}" / f"infer_{split}" / "edge_maps" / f"{sample_id}.png"  # noqa: E731
            panels = [
                (inputs_dir / "images" / split / f"{sample_id}.jpg", f"{sample_id}"),
                (inputs_dir / "HED_map" / split / f"{sample_id}_edge.png", "HED"),
                (inputs_dir / "GT_map" / split / f"{sample_id}_gt.png", "GT"),
                (edge_dir("full"), "Full"),
                (edge_dir(profile), f"{short_label(profile)} ({kind}, d={diff:+.3f})"),
            ]
            for col, (image_path, title) in enumerate(panels):
                axes[row, col].imshow(Image.open(image_path), cmap="gray")
                axes[row, col].set_title(title, fontsize=7)
                axes[row, col].axis("off")
        figure.suptitle(f"{algorithm.upper()} seed {seed}: representative success/failure vs. Full")
        figure.tight_layout()
        path = output_dir / f"representative_cases_{algorithm}.png"
        figure.savefig(path, dpi=110)
        plt.close(figure)
        paths.append(path)
    return paths


def interpret(row: pd.Series) -> str:
    if row["wilcoxon_p_holm"] >= 0.05:
        return "유의한 차이 없음(중복 가능성)"
    direction = "성능 저하(구성요소 기여)" if row["mean_diff"] < 0 else "성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성)"
    if abs(row["mean_diff"]) < 0.005:
        return f"통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): {direction}"
    return f"유의한 {direction}"


def build_report(
    run_table: pd.DataFrame,
    summary: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    ods_comparison: pd.DataFrame | None,
    figures: dict[str, str],
    manifest_example: dict[str, object] | None,
    n_images: int,
) -> str:
    lines: list[str] = ["# HED 후처리 강화학습 Ablation Study 결과", ""]
    seeds = sorted(run_table["seed"].unique())
    commits = sorted({str(c) for c in run_table["git_commit"].dropna().unique()})
    lines += [
        f"- 평가: test {n_images}장, seed {', '.join(map(str, seeds))}. 모든 조건에서 검증 기준(validation final boundary-aware F1)으로 선택한 best checkpoint를 사용했고, GT-free 고정 30-step 추론 후 사후 GT로 평가했다.",
        f"- 실험 코드 commit: {', '.join(c[:10] for c in commits) if commits else '-'} (run manifest 기록).",
        "- 표의 ± 는 seed 수준 평균의 표준편차(ddof=0)이며, 통계 검정은 seed 평균 후 이미지 단위 paired difference에 대해 수행했다.",
        "",
        "## 1. 알고리즘별 성능·계산비용 (표 1)",
        "",
    ]
    for algorithm in ALGORITHMS:
        block = summary[summary["algorithm"] == algorithm]
        if block.empty:
            continue
        rows = []
        for _, r in block.iterrows():
            rows.append([
                PROFILE_LABELS[r["profile"]],
                str(int(r["n_seeds"])),
                f"{fmt(r['boundary_f1'])} ± {fmt(r['boundary_f1_std'])}",
                f"{fmt(r['iou'])} ± {fmt(r['iou_std'])}",
                f"{fmt(r['f1'])} ± {fmt(r['f1_std'])}",
                f"{fmt(r['precision'])} / {fmt(r['recall'])}",
                f"{fmt(r['loop_ms'], 1)} ± {fmt(r['loop_ms_std'], 1)}",
                f"{fmt(r['postprocess_ms'], 1)} ± {fmt(r['postprocess_ms_std'], 1)}",
                fmt(r["peak_memory_mb"], 0),
            ])
        header = ["조건", "seeds", "Boundary F1", "IoU", "Pixel F1", "Precision / Recall", "30-step loop (ms/img)", "후처리 (ms/img)", "Peak RAM (MiB)"]
        lines += [f"### {algorithm.upper()}", "", md_table(header, rows), ""]
    lines += [
        "지연시간은 학습과 분리해 run마다 단독 프로세스로 측정했다(이미지 I/O와 모델 로딩 제외, 30-step 정책 루프 기준). Peak RAM은 해당 추론 프로세스 전체(PyTorch 포함)의 최대 working set이다.",
        "",
        "## 2. Full 대비 paired 비교 (표 2)",
        "",
        f"차이 = ablation − Full. 95% CI는 {n_images}개 이미지 bootstrap(10,000회), 효과크기는 Cohen's d_z, p값은 Wilcoxon signed-rank이며 알고리즘별 4개 비교에 Holm 보정을 적용했다.",
        "",
    ]
    for metric, frame in tests.items():
        lines += [f"### {METRIC_LABELS[metric]}" + (" (primary)" if metric == PRIMARY else ""), ""]
        rows = []
        for _, r in frame.iterrows():
            rows.append([
                r["algorithm"].upper(),
                PROFILE_LABELS[r["profile"]],
                f"{r['mean_diff']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]",
                f"{r['cohen_dz']:+.3f}",
                fmt_p(r["wilcoxon_p"]),
                fmt_p(r["wilcoxon_p_holm"]),
                interpret(r) if metric == PRIMARY else "",
            ])
        lines += [md_table(["알고리즘", "조건", "평균 차이 [95% CI]", "d_z", "Wilcoxon p", "Holm p", "해석(Boundary F1)"], rows), ""]

    if ods_comparison is not None and not ods_comparison.empty:
        lines += ["### Full vs. HED-ODS (참고)", "", "HED-ODS는 고정 임계값 0.55(공식 BSDS ODS 임계값, test GT로 선택한 benchmark reference)로 HED를 이진화한 값이며 같은 boundary F1 지표로 평가했다. Full이 HED-ODS를 능가하지 못하면 이 Ablation 결과를 baseline 우월성의 근거로 사용하지 않는다.", ""]
        rows = [
            [r["algorithm"].upper(), f"{r['mean_a']:.4f}", f"{r['mean_b']:.4f}", f"{r['mean_diff']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]", fmt_p(r["wilcoxon_p"])]
            for _, r in ods_comparison.iterrows()
        ]
        lines += [md_table(["알고리즘", "HED-ODS (τ=0.55) BF1", "Full BF1", "Full − ODS [95% CI]", "Wilcoxon p"], rows), ""]

    lines += ["## 3. 그림", ""]
    captions = {
        "seed_variability": "그림 1. 조건별 test boundary F1의 seed 평균과 변동(점=seed).",
        "tradeoff": "그림 2. 성능–계산비용 trade-off (좌: 30-step 정책 루프, 우: 후처리 구간).",
        "image_differences": "그림 3. 이미지별 Full 대비 boundary F1 차이 분포.",
        "action_frequencies": "그림 4. 조건별 행동 빈도(적응 양상).",
        "validation_curves": "그림 5. 검증 boundary F1 학습 곡선(진단).",
        "representative_dqn": "그림 6a. DQN 대표 성공·실패 사례.",
        "representative_ppo": "그림 6b. PPO 대표 성공·실패 사례.",
    }
    for key, caption in captions.items():
        if key in figures:
            lines += [f"![{caption}]({figures[key]})", "", caption, ""]

    lines += ["## 4. 정책 적응 양상 (Adaptation)", ""]
    if "action_noop" in run_table:
        rows = []
        for algorithm in ALGORITHMS:
            for profile in ordered(run_table["profile"], PROFILE_ORDER):
                block = run_table[(run_table["algorithm"] == algorithm) & (run_table["profile"] == profile)]
                if block.empty:
                    continue
                finals = [f"{block[f'{name}_final'].mean():.2f}" if name in ACTIVE_PARAMS[profile] else "-" for name in PARAMS]
                rows.append([algorithm.upper(), PROFILE_LABELS[profile], *finals, f"{block['threshold_unchanged'].mean():.2f}", f"{block['action_noop'].mean():.2f}"])
        header = ["알고리즘", "조건", "threshold 최종", "blur σ 최종", "morph 반경 최종", "NMS 강도 최종", "threshold 불변 이미지 비율", "noop 비율"]
        lines += [
            md_table(header, rows),
            "",
            "최종 파라미터는 test 이미지·seed 평균이며, 우회된 연산의 파라미터는 `-`로 표시했다. 'threshold 불변 이미지 비율'이 높으면 해당 정책이 threshold를 거의 조정하지 못한 것이다.",
            "",
        ]

    lines += ["## 5. 학습·체크포인트 진단", ""]
    rows = []
    for algorithm in ALGORITHMS:
        for profile in ordered(run_table["profile"], PROFILE_ORDER):
            block = run_table[(run_table["algorithm"] == algorithm) & (run_table["profile"] == profile)]
            if block.empty:
                continue
            rows.append([
                algorithm.upper(), PROFILE_LABELS[profile],
                fmt(block["val_bf1_best"].astype(float).mean()), f"{block['best_timestep'].astype(float).mean():.0f}",
                f"{block['actual_timesteps'].astype(float).mean():.0f}", fmt(block["train_hours"].mean(), 2),
            ])
    lines += [md_table(["알고리즘", "조건", "best validation BF1", "best timestep(평균)", "actual timesteps", "학습 시간(h, 평균)"], rows), ""]

    flags = {"full": "O/O/O", "threshold_only": "X/X/X", "no_blur": "X/O/O", "no_morphology": "O/X/O", "no_nms": "O/O/X"}
    action_lists = {
        "full": ALL_ACTIONS,
        "threshold_only": ["threshold_up", "threshold_down", "noop"],
        "no_blur": [a for a in ALL_ACTIONS if not a.startswith("blur")],
        "no_morphology": [a for a in ALL_ACTIONS if not a.startswith("morphology")],
        "no_nms": [a for a in ALL_ACTIONS if not a.startswith("nms")],
    }
    profile_rows = [[PROFILE_LABELS[p], flags[p], str(len(action_lists[p])), ", ".join(action_lists[p])] for p in PROFILE_ORDER]
    lines += [
        "## 6. 해석 시 유의사항",
        "",
        "- 구성요소 제거는 action space 축소(9→3/7)와 동시에 일어나므로 결과는 '연산 제거'와 '탐색공간 축소'의 결합 효과다. 필요하면 9-action masked 보조실험을 추가한다.",
        "- 비활성 연산은 파라미터 고정이 아니라 파이프라인에서 실제로 우회했고, 관측 차원 10은 유지하되 비활성 파라미터 좌표를 0으로 마스킹했다.",
        "- 정답은 단일 결합 GT PNG이므로 원 BSDS 복수 주석자 변동성은 반영되지 않는다. reward 정의는 기존과 동일하게 유지했다.",
        "- PPO가 threshold를 거의 바꾸지 않는 조건은 4장의 행동 빈도와 함께 읽어야 한다.",
        "",
        "## 부록 A. Profile 정의와 action 목록",
        "",
        md_table(["조건", "Blur/Morph/NMS", "Action 수", "Action 목록"], profile_rows).replace("---:", "---"),
        "",
        "## 부록 B. 실행 manifest 예시",
        "",
        "```json",
        json.dumps(manifest_example, indent=2, ensure_ascii=False) if manifest_example else "{}",
        "```",
        "",
        "## 부록 C. 재현 명령",
        "",
        "```powershell",
        "# 단일 학습",
        "python main.py train --algorithm dqn --ablation-profile no_blur --timesteps 200000 --seed 42 --run-name ablation/no_blur/dqn/seed_42",
        "# 일괄 실행 (학습은 병렬, 평가는 단독 직렬)",
        "python scripts/run_ablation.py --profiles full threshold_only no_blur no_morphology no_nms --algorithms dqn ppo --seeds 24 42 123 486 999 --timesteps 200000 --workers 8 --resume",
        "# 집계",
        "python scripts/summarize_ablation.py --runs-dir runs/ablation",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs" / "ablation")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <runs-dir>/report")
    parser.add_argument("--inputs-dir", type=Path, default=PROJECT_ROOT / "inputs")
    parser.add_argument("--ods-rows", type=Path, default=PROJECT_ROOT / "runs" / "paper_recheck" / "hed_ods055" / "test_rows.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    output_dir = (args.output_dir or runs_dir / "report").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_image, run_table = load_runs(runs_dir, args.split)
    seed_mean = seed_mean_per_image(per_image)
    summary = summarize_profiles(run_table)
    n_images = int(seed_mean["sample_id"].nunique())
    has_full = "full" in set(seed_mean["profile"])

    run_table.to_csv(output_dir / "runs_table.csv", index=False)
    summary.to_csv(output_dir / "profile_summary.csv", index=False)
    per_image.to_csv(output_dir / "per_image_all_seeds.csv", index=False)
    seed_mean.to_csv(output_dir / "per_image_seed_mean.csv", index=False)

    tests: dict[str, pd.DataFrame] = {}
    if has_full:
        for metric in (PRIMARY, "iou"):
            tests[metric] = compare_to_full(seed_mean, metric, args.n_boot, args.random_seed)
        pd.concat(tests.values()).to_csv(output_dir / "paired_tests_vs_full.csv", index=False)

    ods_comparison = None
    if args.ods_rows.exists() and has_full:
        ods = pd.read_csv(args.ods_rows, dtype={"sample_id": str}).set_index("sample_id")[PRIMARY].sort_index()
        rng = np.random.default_rng(args.random_seed)
        records = []
        for algorithm in ordered(seed_mean["algorithm"], ALGORITHMS):
            mask = (seed_mean["algorithm"] == algorithm) & (seed_mean["profile"] == "full")
            full = seed_mean[mask].set_index("sample_id")[PRIMARY].sort_index()
            if full.index.equals(ods.index):
                records.append({"algorithm": algorithm, **paired_stats(ods.to_numpy(float), full.to_numpy(float), rng, args.n_boot)})
        ods_comparison = pd.DataFrame(records)
        ods_comparison.to_csv(output_dir / "full_vs_ods.csv", index=False)

    figures: dict[str, str] = {}
    plot_seed_variability(run_table, output_dir / "fig_seed_variability.png")
    figures["seed_variability"] = "fig_seed_variability.png"
    plot_tradeoff(summary, output_dir / "fig_tradeoff.png")
    figures["tradeoff"] = "fig_tradeoff.png"
    if has_full:
        plot_image_differences(seed_mean, output_dir / "fig_image_differences.png")
        figures["image_differences"] = "fig_image_differences.png"
        for path in representative_cases(per_image, runs_dir, args.inputs_dir.resolve(), output_dir, args.split):
            figures[path.stem.replace("cases_", "")] = path.name
    if plot_action_frequencies(run_table, output_dir / "fig_action_frequencies.png"):
        figures["action_frequencies"] = "fig_action_frequencies.png"
    if plot_validation_curves(runs_dir, output_dir / "fig_validation_curves.png"):
        figures["validation_curves"] = "fig_validation_curves.png"

    example_path = next(iter(sorted(runs_dir.glob("full/dqn/seed_*/run_manifest.json"))), None)
    manifest_example = json.loads(example_path.read_text(encoding="utf-8")) if example_path else None
    report = build_report(run_table, summary, tests, ods_comparison, figures, manifest_example, n_images)
    (output_dir / "ablation_report_ko.md").write_text(report, encoding="utf-8")
    print(f"Wrote report and tables to {output_dir}")


if __name__ == "__main__":
    main()
