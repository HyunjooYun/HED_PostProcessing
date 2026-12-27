"""Integrated comparison of HED-Fixed/ODS/Val/Otsu/Val-Grid and the RL policies on the 200 test images.

Seeds are averaged per image first, then the 200 images are compared pairwise (seed-image observations are not
treated as independent). Direction of every difference is (method - reference). Reports the Holm-adjusted p-value
inside each pre-defined family:
  A: each method vs HED-Val (8 comparisons)    B: RL-Full vs HED-Val-Grid (2 comparisons)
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

REFERENCE = "HED-Val"
RL = {
    "DQN-Full": ("dqn", "full"),
    "DQN-Threshold Only": ("dqn", "threshold_only"),
    "PPO-Full": ("ppo", "full"),
    "PPO-Threshold Only": ("ppo", "threshold_only"),
}
ORDER = ["HED-Fixed", "HED-ODS", "HED-Val", "HED-Otsu", "HED-Val-Grid", "DQN-Full", "DQN-Threshold Only", "PPO-Full", "PPO-Threshold Only"]
FAMILY_A = [m for m in ORDER if m != REFERENCE]
FAMILY_B = [("DQN-Full", "HED-Val-Grid"), ("PPO-Full", "HED-Val-Grid")]
COLORS = {
    "HED-Fixed": "#7f7f7f", "HED-ODS": "#2ca02c", "HED-Val": "#1f77b4", "HED-Otsu": "#bcbd22", "HED-Val-Grid": "#9467bd",
    "DQN-Full": "#d62728", "DQN-Threshold Only": "#ff7f0e", "PPO-Full": "#8c564b", "PPO-Threshold Only": "#e377c2",
}
MAP_FOLDERS = {"HED-Val": "val", "HED-Val-Grid": "valgrid", "HED-Fixed": "fixed050", "HED-ODS": "ods055"}
TIE_TOL = 1e-9
METRICS = ("boundary_f1", "iou", "precision", "recall")


def load_methods(args: argparse.Namespace) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    d = args.hed_val_dir
    static_files = {
        "HED-Fixed": d / "hed_fixed_050_test_per_image.csv",
        "HED-ODS": d / "hed_ods_055_test_per_image.csv",
        "HED-Val": d / "hed_val_test_per_image.csv",
        "HED-Val-Grid": d / "hed_val_grid_test_per_image.csv",
        "HED-Otsu": args.otsu_rows,
    }
    frames: dict[str, pd.DataFrame] = {}
    for name, path in static_files.items():
        frames[name] = pd.read_csv(path, dtype={"sample_id": str}).set_index("sample_id").sort_index()
    seed_mean = pd.read_csv(args.ablation_dir / "report" / "per_image_seed_mean.csv", dtype={"sample_id": str})
    per_seed = pd.read_csv(args.ablation_dir / "report" / "per_image_all_seeds.csv", dtype={"sample_id": str})
    for name, (algorithm, profile) in RL.items():
        block = seed_mean[(seed_mean["algorithm"] == algorithm) & (seed_mean["profile"] == profile)]
        frames[name] = block.set_index("sample_id").sort_index()
    ids = frames[REFERENCE].index
    for name, frame in frames.items():
        if not frame.index.equals(ids) or frame.index.has_duplicates or len(frame) != 200:
            raise ValueError(f"{name}: image ids differ from the reference or are duplicated/missing")
    return frames, per_seed


def pair_stats(frames, method: str, reference: str, metric: str, rng, n_boot: int) -> dict[str, object]:
    a = frames[reference][metric].to_numpy(dtype=float)
    b = frames[method][metric].to_numpy(dtype=float)
    diff = b - a
    stats = paired_stats(a, b, rng, n_boot)
    stats.update(
        {
            "method": method, "reference": reference, "metric": metric,
            "win": float((diff > TIE_TOL).mean()), "tie": float((np.abs(diff) <= TIE_TOL).mean()), "loss": float((diff < -TIE_TOL).mean()),
        }
    )
    return stats


def build_statistics(frames, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for metric in ("boundary_f1", "iou"):
        block_a = [pair_stats(frames, m, REFERENCE, metric, rng, n_boot) for m in FAMILY_A]
        for row, adjusted in zip(block_a, holm([float(r["wilcoxon_p"]) for r in block_a])):
            row.update({"family": "A: vs HED-Val", "wilcoxon_p_holm": adjusted})
        block_b = [pair_stats(frames, m, ref, metric, rng, n_boot) for m, ref in FAMILY_B]
        for row, adjusted in zip(block_b, holm([float(r["wilcoxon_p"]) for r in block_b])):
            row.update({"family": "B: RL-Full vs HED-Val-Grid", "wilcoxon_p_holm": adjusted})
        records += block_a + block_b
    return pd.DataFrame(records)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def threshold_text(method: str, selected: dict) -> str:
    return {
        "HED-Fixed": "0.50", "HED-ODS": "0.55 (test-GT benchmark)", "HED-Val": f"{selected['selected_threshold']:.2f} (validation)",
        "HED-Otsu": "image-wise", "HED-Val-Grid": "validation (4 params)",
    }.get(method, "image-wise")


def plot_pareto(table: pd.DataFrame, cost: pd.DataFrame, path: Path) -> list[str]:
    merged = table.merge(cost[["method", "latency_ms_mean"]], on="method")
    fig, axis = plt.subplots(figsize=(8, 5))
    for _, r in merged.iterrows():
        yerr = None if np.isnan(r["bf1_seed_sd"]) else r["bf1_seed_sd"]
        axis.errorbar(r["latency_ms_mean"], r["bf1_mean"], yerr=yerr, fmt="o", color=COLORS[r["method"]], capsize=3)
        axis.annotate(r["method"], (r["latency_ms_mean"], r["bf1_mean"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    frontier, best = [], -1.0
    for _, r in merged.sort_values("latency_ms_mean").iterrows():
        if r["bf1_mean"] > best:
            best = r["bf1_mean"]
            frontier.append(r)
    axis.step([r["latency_ms_mean"] for r in frontier], [r["bf1_mean"] for r in frontier], where="post", color="black", linewidth=1, linestyle="--", label="observed Pareto frontier")
    axis.set_xscale("log")
    axis.set_xlabel("post-processing latency (ms/image, log scale)")
    axis.set_ylabel("test boundary F1")
    axis.grid(alpha=0.3, which="both")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [r["method"] for r in frontier]


def case_figure(frames, per_seed: pd.DataFrame, args: argparse.Namespace, method: str, reference: str, path: Path, seed: int = 42) -> list[dict[str, object]]:
    """3 largest gains, 3 largest losses, 2 closest-to-zero images (rule fixed in advance); difference = method - reference."""
    diff = (frames[method]["boundary_f1"] - frames[reference]["boundary_f1"]).sort_values()
    chosen = [("gain", i) for i in diff.index[::-1][:3]] + [("loss", i) for i in diff.index[:3]]
    rest = diff.drop([i for _, i in chosen])
    chosen += [("near-zero", i) for i in rest.abs().sort_values().index[:2]]

    def map_path(name: str, sample_id: str) -> Path:
        if name in RL:
            algorithm, profile = RL[name]
            return args.ablation_dir / profile / algorithm / f"seed_{seed}" / "infer_test" / "edge_maps" / f"{sample_id}.png"
        folder = MAP_FOLDERS[name]
        return args.hed_val_dir / f"{folder}_binary_maps" / f"{sample_id}_{folder}.png"

    def seed_row(name: str, sample_id: str):
        if name not in RL:
            return None
        algorithm, profile = RL[name]
        block = per_seed[(per_seed["algorithm"] == algorithm) & (per_seed["profile"] == profile) & (per_seed["seed"] == seed) & (per_seed["sample_id"] == sample_id)]
        return block.iloc[0]

    fig, axes = plt.subplots(len(chosen), 5, figsize=(15, 2.7 * len(chosen)), squeeze=False)
    rows = []
    for r, (kind, sample_id) in enumerate(chosen):
        panels = [
            (args.inputs_dir / "images" / "test" / f"{sample_id}.jpg", f"{sample_id} [{kind}]"),
            (args.inputs_dir / "HED_map" / "test" / f"{sample_id}_edge.png", "HED"),
            (args.inputs_dir / "GT_map" / "test" / f"{sample_id}_gt.png", "GT"),
        ]
        for name in (reference, method):
            value = frames[name].loc[sample_id]
            title = f"{name}\nBF1 {value['boundary_f1']:.3f}" + (" (5-seed mean)" if name in RL else f", IoU {value['iou']:.3f}")
            row = seed_row(name, sample_id)
            if row is not None:
                title += f"\nseed {seed}: BF1 {row['boundary_f1']:.3f} P {row['precision']:.2f} R {row['recall']:.2f}"
            panels.append((map_path(name, sample_id), title))
        for c, (image_path, title) in enumerate(panels):
            axes[r, c].imshow(Image.open(image_path), cmap="gray")
            axes[r, c].set_title(title, fontsize=7)
            axes[r, c].axis("off")
        rows.append({"method": method, "reference": reference, "kind": kind, "sample_id": sample_id, "diff_bf1": float(diff[sample_id])})
    fig.suptitle(f"{method} - {reference}: per-image boundary F1 difference (selection by 5-seed mean; RL maps from seed {seed})", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return rows


def adaptation_table(args: argparse.Namespace) -> pd.DataFrame:
    """How much the RL policies actually moved the threshold (all seeds, test)."""
    records = []
    for name, (algorithm, profile) in RL.items():
        stats = {"final_is_0.5": [], "changed": [], "threshold_action_share": []}
        for seed in (24, 42, 123, 486, 999):
            run = args.ablation_dir / profile / algorithm / f"seed_{seed}"
            trajectories = json.loads((run / "infer_test" / "params_trajectory.json").read_text(encoding="utf-8"))
            actions = json.loads((run / "infer_test" / "actions_trace.json").read_text(encoding="utf-8"))
            thresholds = {k: [step["threshold"] for step in v] for k, v in trajectories.items()}
            stats["final_is_0.5"].append(np.mean([abs(v[-1] - 0.5) < 1e-6 for v in thresholds.values()]))
            stats["changed"].append(np.mean([max(abs(x - 0.5) for x in v) > 1e-6 for v in thresholds.values()]))
            stats["threshold_action_share"].append(np.mean([np.mean([a.startswith("threshold") for a in v]) for v in actions.values()]))
        records.append({"method": name, **{k: float(np.mean(v)) for k, v in stats.items()}})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hed-val-dir", type=Path, default=PROJECT_ROOT / "runs" / "hed_val")
    parser.add_argument("--ablation-dir", type=Path, default=PROJECT_ROOT / "runs" / "ablation")
    parser.add_argument("--inputs-dir", type=Path, default=PROJECT_ROOT / "inputs")
    parser.add_argument("--otsu-rows", type=Path, default=PROJECT_ROOT / "runs" / "otsu_binary_maps" / "test" / "rows.csv")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    out = args.hed_val_dir

    frames, per_seed = load_methods(args)
    selected = json.loads((out / "hed_val_selected_threshold.json").read_text(encoding="utf-8"))
    grid = json.loads((out / "hed_val_grid_selected_params.json").read_text(encoding="utf-8"))
    runs_table = pd.read_csv(args.ablation_dir / "report" / "runs_table.csv")

    long_rows = []
    for name in ORDER:
        frame = frames[name]
        reference = frames[REFERENCE]
        for sample_id in frame.index:
            long_rows.append(
                {
                    "method": name, "sample_id": sample_id,
                    **{m: float(frame.loc[sample_id, m]) for m in METRICS},
                    "ref_boundary_f1": float(reference.loc[sample_id, "boundary_f1"]),
                    "diff_boundary_f1": float(frame.loc[sample_id, "boundary_f1"] - reference.loc[sample_id, "boundary_f1"]),
                    "diff_iou": float(frame.loc[sample_id, "iou"] - reference.loc[sample_id, "iou"]),
                }
            )
    pd.DataFrame(long_rows).to_csv(out / "paired_comparison.csv", index=False)

    stats = build_statistics(frames, args.n_boot, args.random_seed)
    stats.to_csv(out / "paired_statistics.csv", index=False)

    table_rows = []
    for name in ORDER:
        frame = frames[name]
        row = {"method": name, "bf1_mean": float(frame["boundary_f1"].mean()), "iou_mean": float(frame["iou"].mean()), "bf1_seed_sd": np.nan}
        if name in RL:
            algorithm, profile = RL[name]
            block = runs_table[(runs_table["algorithm"] == algorithm) & (runs_table["profile"] == profile)]
            row["bf1_seed_sd"] = float(block["boundary_f1"].std(ddof=0))
        table_rows.append(row)
    table = pd.DataFrame(table_rows)

    cost_path = out / "computational_cost.csv"
    cost = pd.read_csv(cost_path) if cost_path.exists() else None
    frontier = plot_pareto(table, cost, out / "pareto_tradeoff.png") if cost is not None else []

    cases: list[dict[str, object]] = []
    for method, reference, file_name in (
        ("DQN-Threshold Only", REFERENCE, "cases_dqn_threshold_only_vs_hed_val.png"),
        ("PPO-Threshold Only", REFERENCE, "cases_ppo_threshold_only_vs_hed_val.png"),
        ("DQN-Full", "HED-Val-Grid", "cases_dqn_full_vs_grid.png"),
        ("PPO-Full", "HED-Val-Grid", "cases_ppo_full_vs_grid.png"),
    ):
        cases += case_figure(frames, per_seed, args, method, reference, out / file_name)
    pd.DataFrame(cases).to_csv(out / "case_selection.csv", index=False)
    adaptation = adaptation_table(args)
    adaptation.to_csv(out / "rl_threshold_adaptation.csv", index=False)

    a_bf1 = stats[(stats["metric"] == "boundary_f1") & stats["family"].str.startswith("A")].set_index("method")
    a_iou = stats[(stats["metric"] == "iou") & stats["family"].str.startswith("A")].set_index("method")
    rows = []
    for _, r in table.iterrows():
        name = r["method"]
        sd = "" if np.isnan(r["bf1_seed_sd"]) else f" ± {r['bf1_seed_sd']:.4f}"
        if name == REFERENCE:
            rows.append([name, threshold_text(name, selected), f"{r['bf1_mean']:.4f}", f"{r['iou_mean']:.4f}", "Reference", "-", "-", "-"])
            continue
        s = a_bf1.loc[name]
        rows.append([
            name, threshold_text(name, selected), f"{r['bf1_mean']:.4f}{sd}", f"{r['iou_mean']:.4f}", f"{s['mean_diff']:+.4f}",
            f"[{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}]", fmt_p(s["wilcoxon_p_holm"]), f"{s['win']:.2f}/{s['tie']:.2f}/{s['loss']:.2f}",
        ])
    main_table = md_table(["Method", "Threshold", "Mean BF1 (± seed SD)", "IoU", "Δ BF1 vs HED-Val", "95% CI", "Holm p", "Win/Tie/Loss"], rows)
    iou_rows = [[m, f"{a_iou.loc[m, 'mean_diff']:+.4f}", f"[{a_iou.loc[m, 'ci95_low']:+.4f}, {a_iou.loc[m, 'ci95_high']:+.4f}]", f"{a_iou.loc[m, 'cohen_dz']:+.2f}", fmt_p(a_iou.loc[m, "wilcoxon_p_holm"])] for m in FAMILY_A]
    b_stats = stats[(stats["metric"] == "boundary_f1") & stats["family"].str.startswith("B")]
    b_rows = [
        [f"{r['method']} − {r['reference']}", f"{r['mean_diff']:+.4f}", f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]", f"{r['cohen_dz']:+.2f}", fmt_p(r["wilcoxon_p_holm"]), f"{r['win']:.2f}/{r['tie']:.2f}/{r['loss']:.2f}"]
        for _, r in b_stats.iterrows()
    ]
    effect_rows = [[m, f"{a_bf1.loc[m, 'cohen_dz']:+.2f}", f"{a_bf1.loc[m, 'rank_biserial']:+.2f}", fmt_p(a_bf1.loc[m, "wilcoxon_p"])] for m in FAMILY_A]

    cost_md = ""
    if cost is not None:
        cost_rows = [
            [r["method"], f"{r['latency_ms_mean']:.3f} ± {r['latency_ms_sd']:.3f}", f"{r['pure_postprocess_ms_mean']:.3f}", f"{r['throughput_images_per_s']:.2f}", f"{r['peak_working_set_mib']:.0f}", f"{r['one_off_cost_type']}: {r['one_off_cost_seconds']:.0f} s"]
            for _, r in cost.iterrows()
        ]
        cost_md = md_table(["Method", "Latency (ms/img, mean ± SD)", "Pure post-proc. (ms)", "Throughput (img/s)", "Peak RAM (MiB)", "One-off cost"], cost_rows)
    adapt_rows = [[r["method"], f"{r['final_is_0.5']:.2f}", f"{r['changed']:.2f}", f"{r['threshold_action_share']:.2f}"] for _, r in adaptation.iterrows()]
    case_rows = [[f"{c['method']} − {c['reference']}", c["kind"], c["sample_id"], f"{c['diff_bf1']:+.4f}"] for c in cases]

    report = f"""# HED-Val 및 HED-Val-Grid 비교 결과

- 선정: validation 100장, 임계값 후보 99개 × 100장 = 9,900건 평가. 선택된 HED-Val 임계값 τ = {selected['selected_threshold']:.2f} (validation BF1 {selected['val_mean_bf1']:.4f}).
- HED-Val-Grid: 후보 {grid['combinations']:,}조합 × 100장 = {grid['validation_evaluations']:,}건, 선택 조합 {grid['selected']}.
- 비교 대상: test 200장. RL은 5개 seed의 이미지별 BF1을 먼저 평균한 뒤 대응 비교한다(seed-image 관측치를 독립 표본으로 취급하지 않음). 차이 방향은 (방법 − HED-Val).
- 통계: 95% paired bootstrap CI({args.n_boot:,}회, RNG seed {args.random_seed}), Wilcoxon signed-rank, Holm 보정(family A: 8개 비교, family B: 2개 비교).
- ODS(0.55)는 test GT로 선택한 benchmark 참고치이고, HED-Val은 독립 test 비교 기준이다.

## 1. Baseline 비교표 (boundary F1 기준)

{main_table}

± 는 RL의 5개 seed 평균 BF1에 대한 표준편차(population)다. 신뢰구간은 이미지 간 변동만 반영하며 학습 seed 변동은 별도로 보고한다. 유의하지 않은 차이를 동등성으로 해석하지 않는다.

## 2. IoU 기준 family A

{md_table(['Method', 'Δ IoU vs HED-Val', '95% CI', 'Cohen d_z', 'Holm p'], iou_rows)}

## 3. 효과크기와 보정 전 p (BF1, family A)

{md_table(['Method', 'Cohen d_z', 'rank-biserial', 'Wilcoxon p (unadjusted)'], effect_rows)}

## 4. 정적 다중 파라미터 최적화 vs RL-Full (family B, BF1)

{md_table(['비교', 'Δ BF1', '95% CI', 'Cohen d_z', 'Holm p', 'Win/Tie/Loss'], b_rows)}

## 5. 계산비용

{cost_md}

관측된 Pareto frontier(성능 최대, 지연 최소): {', '.join(frontier)}.

## 6. RL 임계값 적응 (test, 5 seed 평균)

{md_table(['Method', '최종 임계값 = 0.50인 이미지 비율', '30 step 중 임계값이 한 번이라도 변한 이미지 비율', '임계값 행동 비율'], adapt_rows)}

최종 임계값이 0.50이라고 해서 중간에 변경이 없었다는 뜻은 아니다. 두 번째 열이 중간 변경 여부를 나타낸다.

## 7. 이미지별 사례 (선정 규칙: 이득 상위 3, 저하 상위 3, 차이 절댓값 최소 2)

{md_table(['비교', '구분', 'image', 'Δ BF1 (5-seed 평균)'], case_rows)}

그림: `cases_dqn_threshold_only_vs_hed_val.png`, `cases_ppo_threshold_only_vs_hed_val.png`, `cases_dqn_full_vs_grid.png`, `cases_ppo_full_vs_grid.png`. 사례는 seed 평균으로 선정했고 그림의 RL 지도는 seed 42의 출력이다.
"""
    (out / "hed_val_comparison_report_ko.md").write_text(report, encoding="utf-8")
    print(f"Wrote {out / 'hed_val_comparison_report_ko.md'}")


if __name__ == "__main__":
    main()
