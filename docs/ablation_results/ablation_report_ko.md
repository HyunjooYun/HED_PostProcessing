# HED 후처리 강화학습 Ablation Study 결과

- 평가: test 200장, seed 24, 42, 123, 486, 999. 모든 조건에서 검증 기준(validation final boundary-aware F1)으로 선택한 best checkpoint를 사용했고, GT-free 고정 30-step 추론 후 사후 GT로 평가했다.
- 실험 코드 commit: be8bb85694 (run manifest 기록).
- 표의 ± 는 seed 수준 평균의 표준편차(ddof=0)이며, 통계 검정은 seed 평균 후 이미지 단위 paired difference에 대해 수행했다.

## 1. 알고리즘별 성능·계산비용 (표 1)

### DQN

| 조건 | seeds | Boundary F1 | IoU | Pixel F1 | Precision / Recall | 30-step loop (ms/img) | 후처리 (ms/img) | Peak RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 Full | 5 | 0.7513 ± 0.0014 | 0.2556 ± 0.0020 | 0.4042 ± 0.0026 | 0.2956 / 0.6826 | 194.0 ± 3.7 | 177.3 ± 3.4 | 484 |
| A1 Threshold only | 5 | 0.7543 ± 0.0017 | 0.2583 ± 0.0016 | 0.4077 ± 0.0020 | 0.3011 / 0.6764 | 18.3 ± 0.3 | 4.3 ± 0.1 | 476 |
| A2 Without Blur | 5 | 0.7519 ± 0.0010 | 0.2559 ± 0.0016 | 0.4046 ± 0.0022 | 0.2960 / 0.6827 | 167.1 ± 8.2 | 150.6 ± 7.8 | 482 |
| A3 Without Morphology | 5 | 0.7541 ± 0.0010 | 0.2583 ± 0.0016 | 0.4078 ± 0.0020 | 0.3006 / 0.6757 | 48.6 ± 3.3 | 33.8 ± 3.2 | 481 |
| A4 Without NMS | 5 | 0.7530 ± 0.0010 | 0.2565 ± 0.0024 | 0.4055 ± 0.0030 | 0.2965 / 0.6809 | 180.5 ± 3.1 | 163.8 ± 2.4 | 481 |

### PPO

| 조건 | seeds | Boundary F1 | IoU | Pixel F1 | Precision / Recall | 30-step loop (ms/img) | 후처리 (ms/img) | Peak RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 Full | 5 | 0.7522 ± 0.0004 | 0.2590 ± 0.0000 | 0.4088 ± 0.0000 | 0.3036 / 0.6692 | 193.2 ± 10.5 | 174.0 ± 9.7 | 488 |
| A1 Threshold only | 5 | 0.7557 ± 0.0009 | 0.2594 ± 0.0012 | 0.4093 ± 0.0016 | 0.3021 / 0.6727 | 20.3 ± 0.3 | 4.3 ± 0.0 | 480 |
| A2 Without Blur | 5 | 0.7524 ± 0.0009 | 0.2571 ± 0.0026 | 0.4063 ± 0.0034 | 0.2988 / 0.6770 | 166.0 ± 6.5 | 147.4 ± 6.0 | 485 |
| A3 Without Morphology | 5 | 0.7550 ± 0.0002 | 0.2613 ± 0.0001 | 0.4117 ± 0.0001 | 0.3078 / 0.6639 | 50.1 ± 3.6 | 33.2 ± 3.4 | 485 |
| A4 Without NMS | 5 | 0.7514 ± 0.0022 | 0.2586 ± 0.0012 | 0.4082 ± 0.0016 | 0.3031 / 0.6682 | 183.1 ± 3.1 | 164.1 ± 2.3 | 484 |

지연시간은 학습과 분리해 run마다 단독 프로세스로 측정했다(이미지 I/O와 모델 로딩 제외, 30-step 정책 루프 기준). Peak RAM은 해당 추론 프로세스 전체(PyTorch 포함)의 최대 working set이다.

## 2. Full 대비 paired 비교 (표 2)

차이 = ablation − Full. 95% CI는 200개 이미지 bootstrap(10,000회), 효과크기는 Cohen's d_z, p값은 Wilcoxon signed-rank이며 알고리즘별 4개 비교에 Holm 보정을 적용했다.

### Boundary F1 (primary)

| 알고리즘 | 조건 | 평균 차이 [95% CI] | d_z | Wilcoxon p | Holm p | 해석(Boundary F1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | A1 Threshold only | +0.0030 [+0.0024, +0.0035] | +0.753 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| DQN | A2 Without Blur | +0.0005 [-0.0000, +0.0011] | +0.144 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| DQN | A3 Without Morphology | +0.0028 [+0.0024, +0.0033] | +0.912 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| DQN | A4 Without NMS | +0.0017 [+0.0012, +0.0022] | +0.484 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| PPO | A1 Threshold only | +0.0035 [+0.0025, +0.0046] | +0.468 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| PPO | A2 Without Blur | +0.0002 [-0.0004, +0.0008] | +0.042 | 0.356 | 0.356 | 유의한 차이 없음(중복 가능성) |
| PPO | A3 Without Morphology | +0.0028 [+0.0026, +0.0031] | +1.537 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 향상(과도한 후처리 또는 탐색 난이도 증가 가능성) |
| PPO | A4 Without NMS | -0.0008 [-0.0011, -0.0005] | -0.337 | <0.001 | <0.001 | 통계적으로 유의하나 효과 매우 작음(|Δ|<0.005): 성능 저하(구성요소 기여) |

### IoU

| 알고리즘 | 조건 | 평균 차이 [95% CI] | d_z | Wilcoxon p | Holm p | 해석(Boundary F1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | A1 Threshold only | +0.0028 [+0.0023, +0.0032] | +0.796 | <0.001 | <0.001 |  |
| DQN | A2 Without Blur | +0.0003 [-0.0001, +0.0008] | +0.100 | 0.087 | 0.087 |  |
| DQN | A3 Without Morphology | +0.0028 [+0.0024, +0.0032] | +0.952 | <0.001 | <0.001 |  |
| DQN | A4 Without NMS | +0.0009 [+0.0004, +0.0014] | +0.256 | <0.001 | <0.001 |  |
| PPO | A1 Threshold only | +0.0004 [-0.0003, +0.0010] | +0.088 | 0.002 | 0.004 |  |
| PPO | A2 Without Blur | -0.0019 [-0.0023, -0.0016] | -0.754 | <0.001 | <0.001 |  |
| PPO | A3 Without Morphology | +0.0023 [+0.0021, +0.0025] | +1.371 | <0.001 | <0.001 |  |
| PPO | A4 Without NMS | -0.0004 [-0.0008, -0.0001] | -0.185 | 0.004 | 0.004 |  |

### Full vs. HED-ODS (참고)

HED-ODS는 고정 임계값 0.55(공식 BSDS ODS 임계값, test GT로 선택한 benchmark reference)로 HED를 이진화한 값이며 같은 boundary F1 지표로 평가했다. Full이 HED-ODS를 능가하지 못하면 이 Ablation 결과를 baseline 우월성의 근거로 사용하지 않는다.

| 알고리즘 | HED-ODS (τ=0.55) BF1 | Full BF1 | Full − ODS [95% CI] | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| DQN | 0.7542 | 0.7513 | -0.0029 [-0.0057, +0.0001] | <0.001 |
| PPO | 0.7542 | 0.7522 | -0.0020 [-0.0038, -0.0001] | 0.004 |

## 3. 그림

![그림 1. 조건별 test boundary F1의 seed 평균과 변동(점=seed).](fig_seed_variability.png)

그림 1. 조건별 test boundary F1의 seed 평균과 변동(점=seed).

![그림 2. 성능–계산비용 trade-off (좌: 30-step 정책 루프, 우: 후처리 구간).](fig_tradeoff.png)

그림 2. 성능–계산비용 trade-off (좌: 30-step 정책 루프, 우: 후처리 구간).

![그림 3. 이미지별 Full 대비 boundary F1 차이 분포.](fig_image_differences.png)

그림 3. 이미지별 Full 대비 boundary F1 차이 분포.

![그림 4. 조건별 행동 빈도(적응 양상).](fig_action_frequencies.png)

그림 4. 조건별 행동 빈도(적응 양상).

![그림 5. 검증 boundary F1 학습 곡선(진단).](fig_validation_curves.png)

그림 5. 검증 boundary F1 학습 곡선(진단).

![그림 6a. DQN 대표 성공·실패 사례.](representative_cases_dqn.png)

그림 6a. DQN 대표 성공·실패 사례.

![그림 6b. PPO 대표 성공·실패 사례.](representative_cases_ppo.png)

그림 6b. PPO 대표 성공·실패 사례.

## 4. 정책 적응 양상 (Adaptation)

| 알고리즘 | 조건 | threshold 최종 | blur σ 최종 | morph 반경 최종 | NMS 강도 최종 | threshold 불변 이미지 비율 | noop 비율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | A0 Full | 0.48 | 0.27 | 1.00 | 0.67 | 0.68 | 0.16 |
| DQN | A1 Threshold only | 0.48 | - | - | - | 0.69 | 0.73 |
| DQN | A2 Without Blur | 0.48 | - | 1.00 | 0.47 | 0.69 | 0.01 |
| DQN | A3 Without Morphology | 0.48 | 0.29 | - | 0.35 | 0.72 | 0.20 |
| DQN | A4 Without NMS | 0.49 | 0.21 | 1.00 | - | 0.65 | 0.17 |
| PPO | A0 Full | 0.50 | 0.20 | 1.00 | 0.42 | 1.00 | 0.00 |
| PPO | A1 Threshold only | 0.49 | - | - | - | 0.74 | 0.79 |
| PPO | A2 Without Blur | 0.49 | - | 1.00 | 0.32 | 0.80 | 0.00 |
| PPO | A3 Without Morphology | 0.50 | 0.20 | - | 0.32 | 0.99 | 0.11 |
| PPO | A4 Without NMS | 0.50 | 0.36 | 1.00 | - | 0.86 | 0.20 |

최종 파라미터는 test 이미지·seed 평균이며, 우회된 연산의 파라미터는 `-`로 표시했다. 'threshold 불변 이미지 비율'이 높으면 해당 정책이 threshold를 거의 조정하지 못한 것이다.

## 5. 학습·체크포인트 진단

| 알고리즘 | 조건 | best validation BF1 | best timestep(평균) | actual timesteps | 학습 시간(h, 평균) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQN | A0 Full | 0.7546 | 117800 | 200000 | 2.25 |
| DQN | A1 Threshold only | 0.7582 | 114000 | 200000 | 0.38 |
| DQN | A2 Without Blur | 0.7558 | 117000 | 200000 | 1.99 |
| DQN | A3 Without Morphology | 0.7570 | 133000 | 200000 | 0.68 |
| DQN | A4 Without NMS | 0.7558 | 88800 | 200000 | 2.08 |
| PPO | A0 Full | 0.7529 | 36000 | 200192 | 2.19 |
| PPO | A1 Threshold only | 0.7578 | 112600 | 200192 | 0.40 |
| PPO | A2 Without Blur | 0.7539 | 50600 | 200192 | 2.07 |
| PPO | A3 Without Morphology | 0.7558 | 90800 | 200192 | 0.72 |
| PPO | A4 Without NMS | 0.7524 | 14800 | 200192 | 2.14 |

## 6. 해석 시 유의사항

- 구성요소 제거는 action space 축소(9→3/7)와 동시에 일어나므로 결과는 '연산 제거'와 '탐색공간 축소'의 결합 효과다. 필요하면 9-action masked 보조실험을 추가한다.
- 비활성 연산은 파라미터 고정이 아니라 파이프라인에서 실제로 우회했고, 관측 차원 10은 유지하되 비활성 파라미터 좌표를 0으로 마스킹했다.
- 정답은 단일 결합 GT PNG이므로 원 BSDS 복수 주석자 변동성은 반영되지 않는다. reward 정의는 기존과 동일하게 유지했다.
- PPO가 threshold를 거의 바꾸지 않는 조건은 4장의 행동 빈도와 함께 읽어야 한다.

## 부록 A. Profile 정의와 action 목록

| 조건 | Blur/Morph/NMS | Action 수 | Action 목록 |
| --- | --- | --- | --- |
| A0 Full | O/O/O | 9 | threshold_up, threshold_down, blur_up, blur_down, morphology_up, morphology_down, nms_up, nms_down, noop |
| A1 Threshold only | X/X/X | 3 | threshold_up, threshold_down, noop |
| A2 Without Blur | X/O/O | 7 | threshold_up, threshold_down, morphology_up, morphology_down, nms_up, nms_down, noop |
| A3 Without Morphology | O/X/O | 7 | threshold_up, threshold_down, blur_up, blur_down, nms_up, nms_down, noop |
| A4 Without NMS | O/O/X | 7 | threshold_up, threshold_down, blur_up, blur_down, morphology_up, morphology_down, noop |

## 부록 B. 실행 manifest 예시

```json
{
  "status": "evaluated",
  "created_at": "2026-12-21T16:56:07.004319+00:00",
  "algorithm": "dqn",
  "profile": {
    "name": "full",
    "use_blur": true,
    "use_morphology": true,
    "use_nms": true,
    "active_actions": [
      "threshold_up",
      "threshold_down",
      "blur_up",
      "blur_down",
      "morphology_up",
      "morphology_down",
      "nms_up",
      "nms_down",
      "noop"
    ]
  },
  "action_space_size": 9,
  "seed": 123,
  "requested_timesteps": 200000,
  "actual_timesteps": 200000,
  "checkpoint_selection": {
    "criterion": "validation final boundary-aware F1 mean (fixed GT-free 30-step rollout)",
    "tie_break": "earliest timestep",
    "eval_interval_timesteps": 1000
  },
  "best_checkpoint": {
    "path": "best_model/best_model.zip",
    "timestep": 108000,
    "val_bf1_mean": 0.7532053495754508
  },
  "final_checkpoint": {
    "path": "final_model.zip",
    "timestep": 200000
  },
  "data": {
    "train_split": "train",
    "validation_split": "val",
    "test_split": "test",
    "boundary_tolerance": 2.8284271247461903,
    "max_episode_steps": 30
  },
  "git": {
    "commit": "be8bb856942bb9efdae6b6d8e318ae501d48d889",
    "code_dirty": true
  },
  "packages": {
    "stable-baselines3": "2.8.0",
    "torch": "2.11.0",
    "numpy": "2.4.4",
    "gymnasium": "1.2.3",
    "Pillow": "12.2.0",
    "scipy": "1.18.1",
    "pandas": "3.0.2",
    "matplotlib": "3.10.8"
  },
  "python": "3.14.1",
  "platform": "Windows-11-10.0.22631-SP0",
  "completed_at": "2026-12-21T19:08:56.492970+00:00",
  "train_elapsed_seconds": 7965.768247500062,
  "evaluated_split": "test"
}
```

## 부록 C. 재현 명령

```powershell
# 단일 학습
python main.py train --algorithm dqn --ablation-profile no_blur --timesteps 200000 --seed 42 --run-name ablation/no_blur/dqn/seed_42
# 일괄 실행 (학습은 병렬, 평가는 단독 직렬)
python scripts/run_ablation.py --profiles full threshold_only no_blur no_morphology no_nms --algorithms dqn ppo --seeds 24 42 123 486 999 --timesteps 200000 --workers 8 --resume
# 집계
python scripts/summarize_ablation.py --runs-dir runs/ablation
```
