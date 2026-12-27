# HED 후처리 강화학습 Ablation Study 결과

- 실험일: 2026-12-21 ~ 2026-12-22
- 조건: 5개 profile × DQN/PPO × 5 seed (24, 42, 123, 486, 999) = 50 run, 각 200,000 timesteps (PPO는 200,192)
- 평가: test 200장. 모든 조건에서 validation final boundary-aware F1이 가장 높은 checkpoint를 사용하고, GT 없이 고정 30-step 추론한 뒤 사후에 GT로 평가했다.
- 코드 기준 commit: `be8bb85` + 미커밋 변경(manifest에 `code_dirty: true`로 기록)
- 전체 리포트와 CSV·그림: [ablation_results/](./ablation_results/) (`ablation_report_ko.md` 포함). 원본 run 폴더(`runs/ablation/`)는 git 추적 대상이 아니라 저장소에 없다.

## 1. 요약

1. **성능 차이는 모든 조건에서 매우 작다.** Full 대비 boundary F1 차이는 대부분 0.003 이하이고, 200장 paired 검정에서 통계적으로 유의하더라도 실질적 효과는 작다.
2. **Threshold only가 가장 좋거나 동등하다.** DQN 0.7543, PPO 0.7557로 Full(0.7513, 0.7522)보다 높고, HED-ODS(임계값 0.55, 0.7542)와 같은 수준이다. 후처리 시간은 Full의 약 1/40이다.
3. **Morphology가 가장 큰 비용 요인이다.** 제거해도 성능은 같거나 약간 높고(DQN +0.0028, PPO +0.0028) 후처리 지연은 약 175 ms에서 약 34 ms로 줄었다.
4. **Blur와 NMS의 기여는 확인되지 않았다.** Blur 제거는 성능 변화가 없거나(PPO) 극히 작다(DQN +0.0005). NMS 제거는 DQN에서 +0.0017, PPO에서 −0.0008이다.
5. **Full은 HED-ODS(임계값 0.55)를 넘지 못한다.** DQN −0.0029, PPO −0.0020이다. Wilcoxon p는 각각 <0.001, 0.004이지만 DQN의 95% CI가 0을 포함하므로(paired t p=0.057) 차이가 작고 불확실하다. 어느 경우에도 Full이 더 낫다는 근거는 없으며, 기획서 8장 기준에 따라 이 Ablation을 baseline 우월성의 근거로 사용하지 않는다.
6. **PPO는 threshold를 거의 조정하지 못했다.** Full에서 threshold가 시작값 그대로인 이미지가 100%다.

## 2. 성능과 계산비용 (표 1)

± 는 seed 수준 평균의 표준편차(ddof=0, 5 seed)다. 후처리 시간은 이미지 I/O와 모델 로딩을 제외한 30-step 구간이며, 학습이 끝난 뒤 run마다 단독 프로세스로 측정했다.

### DQN

| 조건 | Boundary F1 | IoU | Pixel F1 | Precision / Recall | 30-step loop (ms/img) | 후처리 (ms/img) | 학습 시간(h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 Full | 0.7513 ± 0.0014 | 0.2556 ± 0.0020 | 0.4042 ± 0.0026 | 0.2956 / 0.6826 | 194.0 ± 3.7 | 177.3 ± 3.4 | 2.25 |
| A1 Threshold only | 0.7543 ± 0.0017 | 0.2583 ± 0.0016 | 0.4077 ± 0.0020 | 0.3011 / 0.6764 | 18.3 ± 0.3 | 4.3 ± 0.1 | 0.38 |
| A2 Without Blur | 0.7519 ± 0.0010 | 0.2559 ± 0.0016 | 0.4046 ± 0.0022 | 0.2960 / 0.6827 | 167.1 ± 8.2 | 150.6 ± 7.8 | 1.99 |
| A3 Without Morphology | 0.7541 ± 0.0010 | 0.2583 ± 0.0016 | 0.4078 ± 0.0020 | 0.3006 / 0.6757 | 48.6 ± 3.3 | 33.8 ± 3.2 | 0.68 |
| A4 Without NMS | 0.7530 ± 0.0010 | 0.2565 ± 0.0024 | 0.4055 ± 0.0030 | 0.2965 / 0.6809 | 180.5 ± 3.1 | 163.8 ± 2.4 | 2.08 |

### PPO

| 조건 | Boundary F1 | IoU | Pixel F1 | Precision / Recall | 30-step loop (ms/img) | 후처리 (ms/img) | 학습 시간(h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 Full | 0.7522 ± 0.0004 | 0.2590 ± 0.0000 | 0.4088 ± 0.0000 | 0.3036 / 0.6692 | 193.2 ± 10.5 | 174.0 ± 9.7 | 2.19 |
| A1 Threshold only | 0.7557 ± 0.0009 | 0.2594 ± 0.0012 | 0.4093 ± 0.0016 | 0.3021 / 0.6727 | 20.3 ± 0.3 | 4.3 ± 0.0 | 0.40 |
| A2 Without Blur | 0.7524 ± 0.0009 | 0.2571 ± 0.0026 | 0.4063 ± 0.0034 | 0.2988 / 0.6770 | 166.0 ± 6.5 | 147.4 ± 6.0 | 2.07 |
| A3 Without Morphology | 0.7550 ± 0.0002 | 0.2613 ± 0.0001 | 0.4117 ± 0.0001 | 0.3078 / 0.6639 | 50.1 ± 3.6 | 33.2 ± 3.4 | 0.72 |
| A4 Without NMS | 0.7514 ± 0.0022 | 0.2586 ± 0.0012 | 0.4082 ± 0.0016 | 0.3031 / 0.6682 | 183.1 ± 3.1 | 164.1 ± 2.3 | 2.14 |

Peak RAM은 추론 프로세스 전체(PyTorch 포함) 기준으로 모든 조건에서 약 476~488 MiB로 차이가 없다.

## 3. Full 대비 paired 비교 (표 2)

차이 = ablation − Full. seed를 먼저 평균한 뒤 200개 이미지의 paired difference를 계산했다. 95% CI는 bootstrap(10,000회), 효과크기는 Cohen's d_z, p값은 Wilcoxon signed-rank이며 알고리즘별 4개 비교에 Holm 보정을 적용했다.

### Boundary F1 (primary)

| 알고리즘 | 조건 | 평균 차이 [95% CI] | d_z | Holm p | 해석 |
| --- | --- | ---: | ---: | ---: | --- |
| DQN | A1 Threshold only | +0.0030 [+0.0024, +0.0035] | +0.753 | <0.001 | 유의하나 효과 작음 |
| DQN | A2 Without Blur | +0.0005 [−0.0000, +0.0011] | +0.144 | <0.001 | CI가 0을 포함, 효과 거의 없음 |
| DQN | A3 Without Morphology | +0.0028 [+0.0024, +0.0033] | +0.912 | <0.001 | 유의하나 효과 작음 |
| DQN | A4 Without NMS | +0.0017 [+0.0012, +0.0022] | +0.484 | <0.001 | 유의하나 효과 작음 |
| PPO | A1 Threshold only | +0.0035 [+0.0025, +0.0046] | +0.468 | <0.001 | 유의하나 효과 작음 |
| PPO | A2 Without Blur | +0.0002 [−0.0004, +0.0008] | +0.042 | 0.356 | 차이 없음 |
| PPO | A3 Without Morphology | +0.0028 [+0.0026, +0.0031] | +1.537 | <0.001 | 유의하나 효과 작음 |
| PPO | A4 Without NMS | −0.0008 [−0.0011, −0.0005] | −0.337 | <0.001 | 유의하게 낮으나 효과 작음 |

### IoU (secondary)

| 알고리즘 | 조건 | 평균 차이 [95% CI] | d_z | Holm p |
| --- | --- | ---: | ---: | ---: |
| DQN | A1 Threshold only | +0.0028 [+0.0023, +0.0032] | +0.796 | <0.001 |
| DQN | A2 Without Blur | +0.0003 [−0.0001, +0.0008] | +0.100 | 0.087 |
| DQN | A3 Without Morphology | +0.0028 [+0.0024, +0.0032] | +0.952 | <0.001 |
| DQN | A4 Without NMS | +0.0009 [+0.0004, +0.0014] | +0.256 | <0.001 |
| PPO | A1 Threshold only | +0.0004 [−0.0003, +0.0010] | +0.088 | 0.004 |
| PPO | A2 Without Blur | −0.0019 [−0.0023, −0.0016] | −0.754 | <0.001 |
| PPO | A3 Without Morphology | +0.0023 [+0.0021, +0.0025] | +1.371 | <0.001 |
| PPO | A4 Without NMS | −0.0004 [−0.0008, −0.0001] | −0.185 | 0.004 |

### Full vs. HED-ODS (참고)

HED-ODS는 HED 출력을 고정 임계값 0.55로 이진화한 값이다(공식 BSDS ODS 임계값, test GT로 선택한 benchmark reference). 같은 프로젝트 boundary F1 지표(허용오차 √8 픽셀)로 test 200장을 계산했으며(`runs/paper_recheck/hed_ods055/`), 공식 BSDS 평가의 ODS F(0.754)와는 다른 지표다. validation에서 선택한 임계값 0.5의 값(0.7551)은 사용하지 않았다.

| 알고리즘 | HED-ODS(0.55) BF1 | Full BF1 | Full − ODS [95% CI] | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| DQN | 0.7542 | 0.7513 | −0.0029 [−0.0057, +0.0001] | <0.001 |
| PPO | 0.7542 | 0.7522 | −0.0020 [−0.0038, −0.0001] | 0.004 |

## 4. 해석

- **구성요소 기여.** 이 설정에서 Blur, Morphology, NMS 중 성능에 분명히 기여한 구성요소는 없다. 제거 후 성능이 낮아진 경우는 PPO Without NMS(−0.0008) 하나뿐이고 크기가 매우 작다. 나머지는 변화가 없거나 소폭 높아졌다.
- **개선의 원인은 구분되지 않는다.** 제거한 조건에서 성능이 약간 높아진 것은 후처리 과다 가능성과 탐색 난이도 감소(action 9개 → 3~7개)로 모두 설명될 수 있다. 연산 제거와 action space 축소가 함께 일어났기 때문이다.
- **계산비용.** Full 대비 Threshold only는 후처리 시간이 약 1/40(177 → 4.3 ms), 학습 시간은 약 1/6(2.25 → 0.38 h)이다. 비용 대부분은 Morphology에서 나오며, 제거하면 후처리 시간이 약 1/5(177 → 34 ms)로 준다. Blur와 NMS 제거는 비용을 거의 줄이지 못한다(각각 약 150 ms, 164 ms).
- **정책 적응(DQN/PPO).** Full에서 threshold가 시작값(0.5) 그대로인 이미지 비율은 DQN 0.68, PPO 1.00이다. PPO는 Full과 Without Morphology에서 사실상 threshold를 조정하지 않았다. 다만 Threshold only에서는 PPO도 0.74로 일부 조정했다. 이 때문에 PPO의 조건 간 차이를 정책이 학습한 효과로 해석하기는 어렵다.
- **baseline 대비.** Full은 두 알고리즘 모두 HED-ODS보다 낮다. 후처리를 줄인 Threshold only가 HED-ODS와 같은 수준이므로, 이 실험은 "다중 후처리를 강화학습으로 조정하면 고정 threshold보다 낫다"는 주장을 지지하지 않는다.

## 5. 정책 적응 양상 (test, seed·이미지 평균)

| 알고리즘 | 조건 | threshold 최종 | blur σ 최종 | morph 반경 최종 | NMS 강도 최종 | threshold 불변 이미지 비율 | noop 비율 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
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

우회한 연산의 파라미터는 `-`로 표시했다. 정책은 대부분 morphology 반경을 최솟값(1)으로, blur σ를 낮은 값으로 이동시켰다.

## 6. 학습·체크포인트 진단

| 알고리즘 | 조건 | best validation BF1 | best timestep(평균) |
| --- | --- | ---: | ---: |
| DQN | A0 Full | 0.7546 | 117,800 |
| DQN | A1 Threshold only | 0.7582 | 114,000 |
| DQN | A2 Without Blur | 0.7558 | 117,000 |
| DQN | A3 Without Morphology | 0.7570 | 133,000 |
| DQN | A4 Without NMS | 0.7558 | 88,800 |
| PPO | A0 Full | 0.7529 | 36,000 |
| PPO | A1 Threshold only | 0.7578 | 112,600 |
| PPO | A2 Without Blur | 0.7539 | 50,600 |
| PPO | A3 Without Morphology | 0.7558 | 90,800 |
| PPO | A4 Without NMS | 0.7524 | 14,800 |

PPO Full, Without Blur, Without NMS는 best checkpoint가 학습 초반(15k~51k)에 나타났다. 이후 학습이 validation 성능을 더 높이지 못했다는 뜻이며, 위 PPO 적응 결과와 일치한다.

## 7. 그림

모든 그림은 [ablation_results/](./ablation_results/)에 있다.

| 파일 | 내용 |
| --- | --- |
| `fig_seed_variability.png` | 조건별 boundary F1의 seed 평균과 변동 |
| `fig_tradeoff.png` | 성능–계산비용 trade-off |
| `fig_image_differences.png` | 이미지별 Full 대비 boundary F1 차이 분포 |
| `fig_action_frequencies.png` | 조건별 행동 빈도 |
| `fig_validation_curves.png` | 검증 boundary F1 학습 곡선 |
| `representative_cases_dqn.png`, `representative_cases_ppo.png` | 대표 성공·실패 사례 |

## 8. 한계

- 구성요소 제거와 action space 축소가 결합되어 있다. 분리하려면 9-action masked 보조실험이 필요하다.
- 정답은 단일 결합 GT PNG이므로 원 BSDS 복수 주석자 변동성은 반영되지 않는다. reward 정의는 기존과 동일하다.
- 5 seed 기준 seed 간 표준편차(약 0.001)가 조건 간 차이(약 0.003)와 같은 규모이므로, 개별 조건 간 순위는 신중히 해석해야 한다.
- 실험은 미커밋 코드 상태에서 수행되었다. 논문 제출 전에 커밋하고 같은 commit으로 재현을 확인하는 것이 좋다.

## 9. 재현

```powershell
& ".venv/Scripts/python.exe" .\scripts\run_ablation.py --workers 12 --resume
& ".venv/Scripts/python.exe" .\scripts\summarize_ablation.py --runs-dir runs\ablation
```

run 폴더 구조와 개별 명령은 README의 "Post-processing ablation study"를 참고한다.
