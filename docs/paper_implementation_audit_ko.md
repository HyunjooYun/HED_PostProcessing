# 논문-구현 정합성 검토 및 수정·검증 절차

## 요약

논문 *A Reinforcement Learning Framework for Post-Processing Pipeline Optimization in Holistically-Nested Edge Detection: Focusing on DQN and PPO*의 핵심 방법은 저장소 구현과 대체로 일치한다. 다만 논문 표를 재현하는 데 쓰인 기준선, 통계 분석의 집계 단위, test 평가의 GT 접근 경로, 그리고 final/best 체크포인트 선택을 명시적으로 통일해야 한다.

중요한 정정: 처음 검토에서는 `runs/ods_binary_maps/threshold_sweep.csv`의 threshold 0.55 행을 test 결과로 잘못 해석했다. 이 sweep은 validation split 결과다. test split에서 threshold 0.55를 직접 평가한 결과는 논문의 기준선 수치와 일치한다.

이 문서는 코드나 논문을 수정한 기록이 아니라, 현재 확인된 사실과 수정·재검증 절차를 정리한 것이다.

## 1. HED-ODS 기준선

### 확인된 수치와 프로토콜

| 평가 경로 | Threshold 선택 | Custom boundary F1 | IoU | 용도 |
| --- | --- | ---: | ---: | --- |
| 논문 기준선 | 공식 BSDS ODS 절차로 test GT를 사용해 선택: 0.55 | 0.7541618 | 0.2704209 | 오프라인 benchmark reference |
| 저장소의 현재 ODS 산출물 | validation에서 자체 metric으로 선택: 0.50 | 0.7550838 | 0.2613932 | validation-selected practical baseline |
| 별도 공식 BSDS 결과 | test GT를 이용한 공식 evaluator | 공식 ODS F = 0.754036 | 해당 custom IoU와 별개 | 공식 benchmark 수치 |

논문의 `0.7542`와 `0.2704`는 현재 test split과 프로젝트 자체 metric으로 threshold 0.55를 적용해 재현된다. 공식 BSDS ODS F-measure `0.754036`은 별도 evaluator의 점수이므로 custom boundary F1 `0.7542`와 같은 측정값으로 취급하지 않는다.

threshold 0.55를 공식 절차로 선택했다는 사실은 test GT를 이용했다는 뜻이다. 따라서 이 기준선은 배포 시 test GT 없이 threshold를 정한 실용 baseline이 아니라 **test-set benchmark reference**로 표시한다.

### 재현 명령

별도 폴더에 이미지별 행과 요약을 저장한다.

```powershell
& .\.venv\Scripts\python.exe .\scripts\evaluate_hed_fixed_threshold.py --threshold 0.55 --split test --output-dir runs\paper_recheck\hed_ods055
```

예상 확인값:

- 이미지 수: 200
- `boundary_f1_mean`: 약 `0.7541618`
- `iou_mean`: 약 `0.2704209`

현재 `runs/ods_binary_maps/ods_threshold.json`은 validation split에서 threshold 0.5를 선택한 산출물이다. 따라서 그 폴더의 threshold sweep 값이나 test summary를 threshold-0.55 기준선으로 인용하지 않는다.

### 논문에서 손볼 위치

1. **Abstract:** threshold 0.55가 test-set official BSDS protocol에서 선택된 값이며, benchmark reference임을 밝힌다. `0.7542`, `0.2704`는 유지한다.
2. **§3.4.1 및 Table 9:** baseline 이름을 `HED-ODS reference (τ = 0.55; test-set benchmark)`처럼 분명히 한다. 표 주석에서 custom boundary F1과 IoU는 프로젝트 metric이며 official BSDS F와 다르다고 밝힌다.
3. **Table 10:** paired 비교에도 같은 threshold-0.55의 이미지별 baseline 행을 사용한다. 현재 저장소의 기본 ODS 행은 threshold 0.5이므로 그대로 사용하지 않는다.
4. **Table 11:** caption에서 threshold 0.55가 test-GT 기준 benchmark reference임을 유지한다.
5. **Table 12 및 Table 14:** Table 14의 end-to-end 지연은 threshold 0.55로 통합 재측정했고, 결과와 측정 범위는 `runs/inference_timing_seed486/cost_report_ko.md`에 기록했다. 후처리 단독 지연(`benchmark_inference.py`)과 메모리(`benchmark_memory.py`)도 threshold 0.55 기준으로 갱신했다(2026-12-27 메모리 재측정, 보고서 표 갱신). 후처리 단독 시간과 end-to-end 시간은 측정 범위가 다르므로 서로 혼용하지 않는다.

`benchmark_end_to_end.py`는 Table 14용으로 threshold 0.55를 사용하고, 후처리 단독 결과와 분리된 CSV/JSON을 생성한다.

### 0.55 통일 재계산 현황 (2026-12-27)

| 산출물 | 상태 |
| --- | --- |
| `runs/paper_recheck/hed_ods055/` (test, τ = 0.55) | 생성. boundary F1 0.7541618, IoU 0.2704209 |
| `scripts/paired_statistical_tests.py` / `runs/paired_stats/` | 기본 HED-ODS 입력을 위 행으로 교체(`--ods-rows`), 재계산 |
| `runs/paper_compare/` 표 (method/table VI/test sample/parameter) | HED-ODS 값을 0.55 기준으로 갱신 |
| `runs/inference_timing_seed486/` 후처리 지연 보고서, 메모리 | 0.55 기준 결과로 갱신 |
| BIPED HED 기준선 `runs/paper_recheck/biped_hed_ods055/` | boundary F1 0.5669, IoU 0.1233 (τ = 0.5에서는 0.5803, 0.1208) |
| Ablation 리포트의 HED-ODS 비교 | 0.55 기준으로 갱신 |

BIPED에서는 HED 기준선이 τ = 0.55에서 DQN(0.5780)·PPO(0.5737)보다 boundary F1이 낮아져, τ = 0.5에서의 순위(HED 0.5803이 둘보다 높음)와 달라진다. IoU는 HED(0.1233)가 여전히 DQN(0.1192)·PPO(0.1196)보다 높다. `runs/biped_seed*_compare/`의 기존 폴더에는 τ = 0.5 HED 값이 그대로 남아 있으므로, BIPED 표에는 위 새 폴더의 값을 사용한다.

## 2. Table 10 paired 검정

### 현재 저장소와 논문 표의 차이

`scripts/paired_statistical_tests.py`는 현재 저장된 threshold-0.5 HED-ODS 행을 사용하고, DQN/PPO와 HED-ODS를 **각 seed별로** 비교한다. 반면 논문 Table 10은 단일 표로 다섯 seed의 결과를 요약한다. 그러므로 현재 `runs/paired_stats/paired_tests.md`의 per-seed p-value를 논문 Table 10의 직접 재현값으로 취급하지 않는다.

### 먼저 체크포인트 선택 기준을 결정

저장소에 final과 validation-best 체크포인트가 모두 있다. 논문은 Table 4에서 final policies라고 설명하지만, validation 성능을 모델 선택에 사용했다고도 기술한다. `scripts/build_all_seed_summary_bestmodel.py`의 주석은 seed 24/42/123/999가 best-model 결과라고 전제하고 seed 486만 best-model 행으로 교체한다. 이 때문에 기존 집계의 체크포인트 provenance가 명확하지 않고, 표끼리 같은 선택 기준을 사용한다고 보장할 수 없다.

다음 중 하나를 정하고, 다섯 seed 전부에 적용한다.

- **Final 기준:** 논문의 “final policy” 표현을 유지한다. 모든 final checkpoint로 결과를 다시 만들고, DQN seed 42의 184,000-step checkpoint는 재학습한다.
- **Validation-best 기준:** validation reward로 고른 `best_model`을 다섯 seed 모두 사용한다. 논문 Table 4, §3.4 및 결과 설명을 “validation-selected best checkpoint”로 수정하고, seed별 선택 timestep을 기록한다.

### 통계 입력 및 집계

1. §1 명령으로 만든 `runs/paper_recheck/hed_ods055/test_rows.csv`를 HED-ODS 입력으로 사용한다.
2. §3 절차로 같은 checkpoint 정책을 사용해 만든 모든 DQN/PPO `test_rows.csv`를 입력으로 사용한다.
3. 세 방법의 행이 정확히 같은 200개 `sample_id`인지 확인한다.
4. 논문 Table 10을 이미지 200장 기준 단일 비교로 유지한다면, 이미지별로 각 알고리즘의 다섯 seed score를 먼저 평균한 뒤 HED-ODS와 paired 비교한다. 결과는 이 다섯 checkpoint에 조건부인 이미지 비교라는 점을 명시한다.
5. seed별 성능을 검정하고 싶다면 현재 스크립트 형식을 유지하되, seed마다 비교 결과를 보고한다. 이를 단일 pooled test라고 표현하지 않는다.
6. bootstrap 신뢰구간, Wilcoxon 검정, Holm 보정의 비교 family를 문서화하고, 표의 차이 방향과 코드의 차이 방향을 일치시킨다.

스크립트에는 baseline 경로를 하드코딩하기보다 `--ods-rows` 옵션을 추가하는 것이 재현에 유리하다. 다섯 seed 평균의 p-value를 보고하는 경우, 이미지 재표집만으로는 훈련 seed 변동성을 반영하지 않으므로 per-seed 결과 또는 seed와 이미지를 함께 재표집하는 계층적 bootstrap을 보조 자료로 고려한다.

## 3. 다섯 seed의 GT-free test 재평가

### 구현과 기존 산출물

전용 GT-free 경로는 `hed_rl/inference.py`의 `run_policy_inference`와 `hed_rl/env.py`의 `HEDInferenceEnv`다. `main.py infer-model`은 결과 map과 파라미터 궤적을 저장하고, `main.py evaluate-outputs`가 추론 후 GT를 읽어 평가한다.

반면 일부 기존 `test_policy_rows.csv`는 `evaluate_policy_episodes`와 GT를 사용하는 `HEDEdgeEnv` 경로에서 생성된 형식이다. 해당 결과가 모두 30 step을 기록했다는 사실은 그 실행에서 조기 종료가 없었다는 뜻이지, GT를 읽지 않았다는 증거는 아니다. 기존 결과 파일은 비교용 reference로만 보존하고, 논문용 점수는 전 seed에서 같은 GT-free 경로로 재생성한다.

### 실행 방법

다음 예시는 DQN seed 24다. 다른 아홉 모델에도 동일하게 실행하며, checkpoint는 §2에서 정한 final 또는 best 기준으로 통일한다.

```powershell
& .\.venv\Scripts\python.exe .\main.py infer-model --model-path .\runs\dqn_seed24_sqrt8\dqn_final.zip --split test --output-dir runs\paper_recheck\infer\dqn_seed24
& .\.venv\Scripts\python.exe .\main.py evaluate-outputs --inference-dir runs\paper_recheck\infer\dqn_seed24 --split test --output-dir runs\paper_recheck\eval\dqn_seed24
```

| Seed | DQN run directory | PPO run directory |
| --- | --- | --- |
| 24 | `runs\dqn_seed24_sqrt8` | `runs\ppo_seed24_sqrt8` |
| 42 | `runs\dqn_sqrt8` | `runs\ppo_sqrt8` |
| 123 | `runs\dqn_seed123_sqrt8_fresh` | `runs\ppo_seed123_sqrt8_fresh` |
| 486 | `runs\dqn_seed486_sqrt8` | `runs\ppo_seed486_sqrt8` |
| 999 | `runs\dqn_seed999_sqrt8` | `runs\ppo_seed999_sqrt8` |

### 확인 항목

- `inference_manifest.json`: count가 200이고 steps가 `[30]`
- `params_trajectory.json`: 이미지별 parameter history 길이가 초기 상태 포함 31
- 각 평가 폴더의 `test_rows.csv`가 200개 sample ID를 가지며 HED-ODS 행과 일치
- `scripts/verify_gt_free_inference.py`를 각 모델에 실행했을 때 GT가 없는 입력에서도 성공하고, GT 존재 여부와 무관하게 map과 trajectory가 동일
- 새 이미지별 metric 행에서 다섯 seed summary와 paired test 입력을 다시 생성

예시 verifier 명령:

```powershell
& .\.venv\Scripts\python.exe .\scripts\verify_gt_free_inference.py --model-path .\runs\dqn_seed24_sqrt8\dqn_final.zip --reference-rows .\runs\dqn_seed24_sqrt8\test_policy_rows.csv --report .\runs\paper_recheck\dqn_seed24_gtfree.json
```

`--reference-rows` 비교는 이전 점수와 새 출력이 일치하는지 확인하는 용도다. 이전 평가가 GT-free였음을 증명하지는 않는다.

Table 4의 test episodic return도 유지한다면, GT-free 추론 중에는 reward를 계산하지 않고 parameter trajectory를 저장한다. 그 후 offline 단계에서 각 step의 출력과 GT를 비교해 30개 reward를 계산하고 합산한다. `evaluate-outputs`는 현재 최종 출력 점수만 계산하므로 이 return 검증에는 별도 offline scoring 로직이 필요하다.

## 4. timestep, checkpoint, 학습시간

### 저장된 checkpoint에서 확인한 timestep

모델을 로드해 `num_timesteps`를 확인한 값은 다음과 같다.

| Seed | DQN final | DQN best | PPO final | PPO best |
| --- | ---: | ---: | ---: | ---: |
| 24 | 200,000 | 197,000 | 200,192 | 13,000 |
| 42 | 184,000 | 184,000 | 200,192 | 6,000 |
| 123 | 200,000 | 196,000 | 200,192 | 1,000 |
| 486 | 200,000 | 200,000 | 200,192 | 91,000 |
| 999 | 200,000 | 63,000 | 200,192 | 3,000 |

best checkpoint는 validation 선택 결과라 final과 timestep이 크게 다를 수 있다. 따라서 checkpoint 선택 기준은 Table 4, Tables 7–10, paired test, parameter summaries 전체에서 통일한다.

체크포인트 하나의 실제 step을 확인하는 명령:

```powershell
& .\.venv\Scripts\python.exe -c "from stable_baselines3 import DQN; m=DQN.load(r'runs\dqn_sqrt8\dqn_final.zip'); print(m.num_timesteps)"
```

PPO는 `DQN` 대신 `PPO`를 불러오고 PPO checkpoint path를 지정한다.

### 논문에 적을 값

- §2.3.3, Table 2, Appendix Tables A2/A3의 `200,000`은 학습 **목표값/requested timesteps**라고 쓴다.
- PPO는 `n_steps=512` rollout 단위 때문에 final checkpoint가 `200,192` step이다. 설정을 바꾸지 않는다면 이를 actual count로 보고한다.
- DQN seed 42 final은 `184,000` step이다. 다섯 seed가 모두 200,000-step run이라고 쓰려면 seed 42를 재학습하고 평가·통계도 다시 만든다. 재학습하지 않으면 미완료 또는 미확인 run이라고 명시하거나 5-seed 완료 주장에 포함하지 않는다.
- 학습시간이 정확한 `model.learn()` duration이 아니라면 §3.5 Table 13에서 **estimated log interval**임을 유지한다.

seed 42 DQN 재학습 명령:

```powershell
& .\.venv\Scripts\python.exe .\main.py train --algorithm dqn --timesteps 200000 --seed 42 --run-name dqn_seed42_retrain
```

### Table 13과 비용 보고서

`runs/inference_timing_seed486/cost_report_ko.md`는 TensorBoard 생성 시각부터 마지막 `time/fps` 이벤트까지의 경과 시간을 사용하며, `model.learn()` 전체 시간의 직접 측정이 아니라고 설명한다. 또한 seed 42 DQN은 완료 여부를 확인할 수 없고, 여러 시드의 실행 구간이 겹쳤을 가능성도 적혀 있다. 따라서 이 값으로 알고리즘의 학습 효율 우위를 주장하지 않는다.

논문 Table 13의 표준편차는 sample SD(`n−1`)이고 비용 보고서의 집계는 population SD(`ddof=0`)다. 같은 다섯 값을 사용해도 DQN은 약 `±9.04` 대 `±8.09`분, PPO는 약 `±13.26` 대 `±11.86`분으로 달라진다. 논문과 보고서에서 SD 기준을 일치시키거나 서로 다른 기준임을 명확히 표시한다.

정확한 학습시간을 앞으로 수집한다면 `hed_rl/training.py`의 `model.learn()` 직전과 직후에 시간을 기록하고, run별 metadata에 requested steps, `model.num_timesteps`, elapsed time, seed, 평가 checkpoint 종류를 함께 저장한다.

## 권장 재작업 순서

1. 모든 표에 사용할 checkpoint를 final 또는 validation-best 중 하나로 확정한다.
2. DQN seed 42를 완료 run으로 쓸지 결정하고, 필요하면 재학습한다.
3. threshold-0.55 baseline과 모든 seed 정책을 GT-free 경로로 재평가한다.
4. 새 이미지별 행으로 다섯 seed summary와 Table 10 paired 검정을 다시 산출한다.
5. Table 4, Tables 7–10 및 Table 13의 표기와 주석을 새 산출물에 맞춘다.
6. Table 12/14는 threshold 조건을 맞춰 재측정하거나, 기존 측정이 threshold 0.5였다고 정확히 표기한다.
