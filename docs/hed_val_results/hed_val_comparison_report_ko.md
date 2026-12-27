# HED-Val 및 HED-Val-Grid 비교 결과

- 선정: validation 100장, 임계값 후보 99개 × 100장 = 9,900건 평가. 선택된 HED-Val 임계값 τ = 0.48 (validation BF1 0.7560).
- HED-Val-Grid: 후보 18,900조합 × 100장 = 1,890,000건, 선택 조합 {'threshold': 0.5, 'blur_sigma': 0.2, 'morphology_radius': 1, 'nms_strength': 0.2, 'mean_bf1': 0.7533328439366914, 'std_bf1': 0.09638349294121266, 'steps_needed': 7, 'rl_reachable': True}.
- 비교 대상: test 200장. RL은 5개 seed의 이미지별 BF1을 먼저 평균한 뒤 대응 비교한다(seed-image 관측치를 독립 표본으로 취급하지 않음). 차이 방향은 (방법 − HED-Val).
- 통계: 95% paired bootstrap CI(10,000회, RNG seed 0), Wilcoxon signed-rank, Holm 보정(family A: 8개 비교, family B: 2개 비교).
- ODS(0.55)는 test GT로 선택한 benchmark 참고치이고, HED-Val은 독립 test 비교 기준이다.

## 1. Baseline 비교표 (boundary F1 기준)

| Method | Threshold | Mean BF1 (± seed SD) | IoU | Δ BF1 vs HED-Val | 95% CI | Holm p | Win/Tie/Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HED-Fixed | 0.50 | 0.7551 | 0.2614 | +0.0007 | [+0.0000, +0.0013] | 0.006 | 0.63/0.00/0.37 |
| HED-ODS | 0.55 (test-GT benchmark) | 0.7542 | 0.2704 | -0.0003 | [-0.0026, +0.0021] | 1.000 | 0.56/0.00/0.45 |
| HED-Val | 0.48 (validation) | 0.7544 | 0.2575 | Reference | - | - | - |
| HED-Otsu | image-wise | 0.7367 | 0.2261 | -0.0177 | [-0.0225, -0.0128] | <0.001 | 0.23/0.00/0.77 |
| HED-Val-Grid | validation (4 params) | 0.7525 | 0.2590 | -0.0019 | [-0.0025, -0.0013] | <0.001 | 0.29/0.00/0.70 |
| DQN-Full | image-wise | 0.7513 ± 0.0014 | 0.2556 | -0.0031 | [-0.0040, -0.0022] | <0.001 | 0.14/0.00/0.85 |
| DQN-Threshold Only | image-wise | 0.7543 ± 0.0017 | 0.2583 | -0.0001 | [-0.0010, +0.0007] | 1.000 | 0.48/0.00/0.52 |
| PPO-Full | image-wise | 0.7522 ± 0.0004 | 0.2590 | -0.0022 | [-0.0029, -0.0016] | <0.001 | 0.27/0.00/0.73 |
| PPO-Threshold Only | image-wise | 0.7557 ± 0.0009 | 0.2594 | +0.0013 | [+0.0006, +0.0020] | <0.001 | 0.61/0.00/0.39 |

± 는 RL의 5개 seed 평균 BF1에 대한 표준편차(population)다. 신뢰구간은 이미지 간 변동만 반영하며 학습 seed 변동은 별도로 보고한다. 유의하지 않은 차이를 동등성으로 해석하지 않는다.

## 2. IoU 기준 family A

| Method | Δ IoU vs HED-Val | 95% CI | Cohen d_z | Holm p |
| --- | --- | --- | --- | --- |
| HED-Fixed | +0.0039 | [+0.0035, +0.0042] | +1.51 | <0.001 |
| HED-ODS | +0.0129 | [+0.0115, +0.0143] | +1.28 | <0.001 |
| HED-Otsu | -0.0314 | [-0.0336, -0.0292] | -1.96 | <0.001 |
| HED-Val-Grid | +0.0015 | [+0.0012, +0.0018] | +0.68 | <0.001 |
| DQN-Full | -0.0019 | [-0.0025, -0.0014] | -0.52 | <0.001 |
| DQN-Threshold Only | +0.0008 | [+0.0002, +0.0014] | +0.17 | <0.001 |
| PPO-Full | +0.0015 | [+0.0012, +0.0018] | +0.68 | <0.001 |
| PPO-Threshold Only | +0.0019 | [+0.0014, +0.0025] | +0.48 | <0.001 |

## 3. 효과크기와 보정 전 p (BF1, family A)

| Method | Cohen d_z | rank-biserial | Wilcoxon p (unadjusted) |
| --- | --- | --- | --- |
| HED-Fixed | +0.14 | +0.25 | 0.002 |
| HED-ODS | -0.01 | +0.04 | 0.633 |
| HED-Otsu | -0.52 | -0.67 | <0.001 |
| HED-Val-Grid | -0.45 | -0.50 | <0.001 |
| DQN-Full | -0.48 | -0.76 | <0.001 |
| DQN-Threshold Only | -0.02 | -0.04 | 0.652 |
| PPO-Full | -0.50 | -0.55 | <0.001 |
| PPO-Threshold Only | +0.25 | +0.30 | <0.001 |

## 4. 정적 다중 파라미터 최적화 vs RL-Full (family B, BF1)

| 비교 | Δ BF1 | 95% CI | Cohen d_z | Holm p | Win/Tie/Loss |
| --- | --- | --- | --- | --- | --- |
| DQN-Full − HED-Val-Grid | -0.0012 | [-0.0025, +0.0000] | -0.14 | <0.001 | 0.27/0.00/0.73 |
| PPO-Full − HED-Val-Grid | -0.0004 | [-0.0004, -0.0003] | -0.79 | <0.001 | 0.12/0.01/0.86 |

## 5. 계산비용

| Method | Latency (ms/img, mean ± SD) | Pure post-proc. (ms) | Throughput (img/s) | Peak RAM (MiB) | One-off cost |
| --- | --- | --- | --- | --- | --- |
| HED-Fixed | 0.090 ± 0.004 | 0.090 | 11061.79 | 394 | none: 0 s |
| HED-ODS | 0.090 ± 0.005 | 0.090 | 11069.55 | 393 | none: 0 s |
| HED-Val | 0.088 ± 0.005 | 0.088 | 11380.55 | 394 | validation search: 18 s |
| HED-Otsu | 0.838 ± 0.066 | 0.838 | 1193.50 | 396 | none: 0 s |
| HED-Val-Grid | 5.535 ± 0.084 | 5.535 | 180.67 | 396 | validation search (parallel workers): 648 s |
| DQN-Full | 212.857 ± 1.792 | 192.466 | 4.70 | 475 | training (mean over 5 seeds): 8095 s |
| DQN-Threshold Only | 19.655 ± 0.290 | 4.731 | 50.88 | 468 | training (mean over 5 seeds): 1360 s |
| PPO-Full | 204.343 ± 1.833 | 184.149 | 4.89 | 477 | training (mean over 5 seeds): 7902 s |
| PPO-Threshold Only | 20.804 ± 0.198 | 4.496 | 48.07 | 470 | training (mean over 5 seeds): 1428 s |

관측된 Pareto frontier(성능 최대, 지연 최소): HED-Val, HED-Fixed, PPO-Threshold Only.

## 6. RL 임계값 적응 (test, 5 seed 평균)

| Method | 최종 임계값 = 0.50인 이미지 비율 | 30 step 중 임계값이 한 번이라도 변한 이미지 비율 | 임계값 행동 비율 |
| --- | --- | --- | --- |
| DQN-Full | 0.68 | 0.32 | 0.01 |
| DQN-Threshold Only | 0.69 | 0.59 | 0.27 |
| PPO-Full | 1.00 | 0.00 | 0.00 |
| PPO-Threshold Only | 0.74 | 0.43 | 0.21 |

최종 임계값이 0.50이라고 해서 중간에 변경이 없었다는 뜻은 아니다. 두 번째 열이 중간 변경 여부를 나타낸다.

## 7. 이미지별 사례 (선정 규칙: 이득 상위 3, 저하 상위 3, 차이 절댓값 최소 2)

| 비교 | 구분 | image | Δ BF1 (5-seed 평균) |
| --- | --- | --- | --- |
| DQN-Threshold Only − HED-Val | gain | 77062 | +0.0206 |
| DQN-Threshold Only − HED-Val | gain | 45000 | +0.0206 |
| DQN-Threshold Only − HED-Val | gain | 14092 | +0.0192 |
| DQN-Threshold Only − HED-Val | loss | 106047 | -0.0413 |
| DQN-Threshold Only − HED-Val | loss | 108069 | -0.0350 |
| DQN-Threshold Only − HED-Val | loss | 196040 | -0.0204 |
| DQN-Threshold Only − HED-Val | near-zero | 36046 | +0.0000 |
| DQN-Threshold Only − HED-Val | near-zero | 14085 | +0.0000 |
| PPO-Threshold Only − HED-Val | gain | 14092 | +0.0341 |
| PPO-Threshold Only − HED-Val | gain | 43033 | +0.0339 |
| PPO-Threshold Only − HED-Val | gain | 49024 | +0.0142 |
| PPO-Threshold Only − HED-Val | loss | 108069 | -0.0145 |
| PPO-Threshold Only − HED-Val | loss | 164046 | -0.0128 |
| PPO-Threshold Only − HED-Val | loss | 112056 | -0.0093 |
| PPO-Threshold Only − HED-Val | near-zero | 3063 | +0.0000 |
| PPO-Threshold Only − HED-Val | near-zero | 79073 | +0.0000 |
| DQN-Full − HED-Val-Grid | gain | 43033 | +0.0565 |
| DQN-Full − HED-Val-Grid | gain | 14092 | +0.0371 |
| DQN-Full − HED-Val-Grid | gain | 77062 | +0.0326 |
| DQN-Full − HED-Val-Grid | loss | 108069 | -0.0512 |
| DQN-Full − HED-Val-Grid | loss | 106047 | -0.0415 |
| DQN-Full − HED-Val-Grid | loss | 103006 | -0.0207 |
| DQN-Full − HED-Val-Grid | near-zero | 81090 | +0.0000 |
| DQN-Full − HED-Val-Grid | near-zero | 285022 | +0.0000 |
| PPO-Full − HED-Val-Grid | gain | 108069 | +0.0001 |
| PPO-Full − HED-Val-Grid | gain | 160067 | +0.0001 |
| PPO-Full − HED-Val-Grid | gain | 232076 | +0.0001 |
| PPO-Full − HED-Val-Grid | loss | 43033 | -0.0033 |
| PPO-Full − HED-Val-Grid | loss | 17067 | -0.0028 |
| PPO-Full − HED-Val-Grid | loss | 385022 | -0.0017 |
| PPO-Full − HED-Val-Grid | near-zero | 112056 | +0.0000 |
| PPO-Full − HED-Val-Grid | near-zero | 70011 | +0.0000 |

그림: `cases_dqn_threshold_only_vs_hed_val.png`, `cases_ppo_threshold_only_vs_hed_val.png`, `cases_dqn_full_vs_grid.png`, `cases_ppo_full_vs_grid.png`. 사례는 seed 평균으로 선정했고 그림의 RL 지도는 seed 42의 출력이다.
