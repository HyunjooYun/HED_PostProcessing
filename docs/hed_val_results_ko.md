# HED-Val 및 HED-Val-Grid 추가 실험 결과

- 실험일: 2026-12-27
- 기획서: `HED_Validation_Baseline_Experiment_Plan_KO.md`
- 데이터: BSDS500, train 200 / validation 100 / test 200, 기존 precomputed HED map, 기존 BF1·IoU 평가 함수(경계 허용 √8 px, 단일 결합 GT PNG)
- 원자료와 그림: [hed_val_results/](./hed_val_results/) (자동 생성 리포트 `hed_val_comparison_report_ko.md` 포함). 코드 기준은 이 저장소의 커밋(manifest에 기록)이다.

## 1. 요약

1. **HED-Val의 임계값은 τ = 0.48**이다(validation BF1 0.7560). test BF1은 **0.7544**로, HED-Fixed(τ = 0.50, 0.7551)와 HED-ODS(τ = 0.55, 0.7542)와 사실상 같은 수준이다. validation에서 최적화한 임계값이 test에서 0.50보다 높지 않았으므로, 단일 전역 임계값 최적화의 여지는 거의 없다.
2. **HED-Val-Grid는 HED-Val보다 낮다.** 네 파라미터를 validation에서 전수 탐색한 결과 test BF1이 0.7525(HED-Val 대비 −0.0019)였다. validation에서도 0.7533으로 HED-Val(0.7560)보다 낮았는데, Full 후처리는 morphology closing을 끌 수 없어(최소 커널 3×3) 단순 임계값에 도달할 수 없기 때문이다.
3. **RL-Full은 HED-Val보다 낮고, 정적 최적화(Grid)와도 비슷하거나 낮다.** DQN-Full −0.0031, PPO-Full −0.0022(HED-Val 대비), Grid 대비 각각 −0.0012, −0.0004다. 다중 파라미터 순차 최적화가 정적 최적화보다 낫다는 근거는 없다.
4. **Threshold-only RL은 HED-Val과 같거나 아주 조금 높다.** DQN은 −0.0001(유의하지 않음), PPO는 +0.0013(Holm p < 0.001). 다만 효과는 매우 작고 seed 표준편차(0.0009~0.0017)와 같은 규모다.
5. **계산비용은 큰 차이가 난다.** HED-Val은 0.088 ms/이미지, RL-Full은 약 200 ms/이미지다(약 2,300배). Threshold-only RL은 약 20 ms다.

## 2. HED-Val 선정 (validation only)

| 항목 | 값 |
| --- | --- |
| 후보 임계값 | 0.01 ~ 0.99, 간격 0.01, 99개 |
| validation 이미지 | 100장, 평가 9,900건 |
| 선정 기준 | 이미지별 BF1 산술평균 최대, 동률(1e-12 이내)이면 가장 작은 임계값 |
| 선정 결과 | **τ = 0.48**, validation BF1 0.7560 ± 0.0944(이미지 SD), 동률 후보 없음 |
| τ = 0.50의 validation BF1 | 0.7557 |
| 탐색 시간(1회성) | 18 s |

검증:
- test GT 접근 감시(audit hook): HED-Val, HED-Fixed, HED-ODS 추론 중 `GT_map` 접근 **0회**, 오프라인 평가에서만 읽음.
- 같은 경로로 재평가한 HED-Fixed(0.50)와 HED-ODS(0.55)는 기존 이미지별 결과와 최대 절대 차이 1.1e-16으로 일치했다.
- 곡선: `hed_val_results/hed_val_threshold_curve.png`

## 3. HED-ODS 확인 (기획서 4장)

- 기존 Ablation에서 HED-ODS로 표기한 BF1 0.7551은 **threshold 0.50** 결과였다(`ods_threshold.json`).
- 0.50은 **HED-Fixed**로 재표기하고, 공식 BSDS ODS 임계값 0.55(test GT로 선택)를 **HED-ODS**로 사용한다. 두 값 모두 같은 test 200장과 같은 평가 함수로 다시 계산했다.
- ODS, 환경, 보상, 관측, 체크포인트 선정, 종료 규칙 어디에서도 HED-ODS가 쓰이지 않으므로 50개 Ablation 정책은 재학습하지 않았다. RL의 초기 임계값 0.50은 baseline 임계값과 무관하다.

## 4. HED-Val-Grid (정적 다중 파라미터 최적화)

| 항목 | 값 |
| --- | --- |
| 후보 | threshold 20 × blur σ 15 × morphology 반경 7 × NMS 강도 9 = **18,900조합** (RL이 만들 수 있는 모든 값, 같은 `run_postprocess` 사용) |
| validation 평가 | 1,890,000건 (전수 탐색), 소요 648 s (28 workers) |
| 선택 조합 | τ = 0.50, σ = 0.2, 반경 = 1, NMS = 0.2 (validation BF1 0.7533) |
| RL 도달 가능성 | 30 step 안에 도달 불가능한 조합은 18,900개 중 **1개**뿐이고 선택 조합(7 step)은 도달 가능. 따라서 전체 grid와 도달 가능 grid의 결과가 같다. |
| test | BF1 0.7525, IoU 0.2590 |

선택 조합은 사실상 "blur 최소, closing 최소, NMS 최소, τ = 0.5"다. 후처리를 최대한 약하게 하는 방향이 최적이었고, 이는 Ablation에서 Blur·Morphology·NMS의 기여가 확인되지 않은 결과와 일치한다. 단, Full 파이프라인은 closing을 끌 수 없어 여전히 HED-Val(순수 임계값)보다 약간 낮다(validation 0.7533 vs 0.7560).

## 5. Baseline 비교 (test 200장, boundary F1)

차이 = 방법 − HED-Val. RL은 5개 seed의 이미지별 BF1을 먼저 평균한 뒤 200장을 대응 비교했다. 95% bootstrap CI(10,000회, 고정 시드), Wilcoxon signed-rank, Holm 보정(family A: 8개 비교)이다. ± 는 seed 평균에 대한 표준편차다.

| Method | Threshold | Mean BF1 | IoU | Δ vs HED-Val | 95% CI | Holm p | Win/Tie/Loss |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| HED-Fixed | 0.50 | 0.7551 | 0.2614 | +0.0007 | [+0.0000, +0.0013] | 0.006 | 0.63/0.00/0.37 |
| HED-ODS (test-GT benchmark) | 0.55 | 0.7542 | 0.2704 | −0.0003 | [−0.0026, +0.0021] | 1.000 | 0.56/0.00/0.45 |
| **HED-Val** | 0.48 (validation) | 0.7544 | 0.2575 | Reference | - | - | - |
| HED-Otsu | image-wise | 0.7367 | 0.2261 | −0.0177 | [−0.0225, −0.0128] | <0.001 | 0.23/0.00/0.77 |
| HED-Val-Grid | validation (4 params) | 0.7525 | 0.2590 | −0.0019 | [−0.0025, −0.0013] | <0.001 | 0.29/0.00/0.70 |
| DQN-Full | image-wise | 0.7513 ± 0.0014 | 0.2556 | −0.0031 | [−0.0040, −0.0022] | <0.001 | 0.14/0.00/0.85 |
| DQN-Threshold Only | image-wise | 0.7543 ± 0.0017 | 0.2583 | −0.0001 | [−0.0010, +0.0007] | 1.000 | 0.48/0.00/0.52 |
| PPO-Full | image-wise | 0.7522 ± 0.0004 | 0.2590 | −0.0022 | [−0.0029, −0.0016] | <0.001 | 0.27/0.00/0.73 |
| PPO-Threshold Only | image-wise | 0.7557 ± 0.0009 | 0.2594 | +0.0013 | [+0.0006, +0.0020] | <0.001 | 0.61/0.00/0.39 |

정적 최적화 vs RL-Full (family B, Holm 보정 2개 비교):

| 비교 | Δ BF1 | 95% CI | Cohen d_z | Holm p |
| --- | ---: | --- | ---: | ---: |
| DQN-Full − HED-Val-Grid | −0.0012 | [−0.0025, +0.0000] | −0.14 | <0.001 |
| PPO-Full − HED-Val-Grid | −0.0004 | [−0.0004, −0.0003] | −0.79 | <0.001 |

IoU, 효과크기, 보정 전 p는 `hed_val_results/paired_statistics.csv`와 자동 리포트에 있다.

### 해석 시 주의
- **HED-Val은 좋은 reference가 아니다.** test에서 HED-Fixed(0.50)가 HED-Val(0.48)보다 nominal로 높다. 그래서 "Threshold-only PPO가 HED-Val보다 +0.0013 높다"는 결과도 HED-Fixed 대비로는 +0.0006에 그친다. 전체 차이가 0.003 이내이므로 실질적 의미는 제한적이다.
- **p값이 작아도 효과는 작다.** 200장 paired 검정은 0.001 수준의 차이도 유의하게 만든다. 신뢰구간은 관측한 정책 집합에 조건부이고, seed 변동(표준편차 0.0004~0.0017)은 따로 봐야 한다.
- **유의하지 않은 차이를 동등성으로 해석하지 않는다.** DQN-Threshold Only와 HED-ODS는 "차이를 검출하지 못했다"는 뜻이다.
- **HED-ODS는 test GT로 선택한 참고치**이고, HED-Val은 독립 비교 기준이다. HED-Val-Grid vs RL-Full 비교는 같은 후처리 함수와 같은 파라미터 후보 위에서 정적/동적 최적화만 비교한다.
- **RL-Full 결과는 구성요소 제거와 별개**이며, 기존 Ablation과 같은 final/best 기준(validation BF1로 선택한 best checkpoint)이다.

## 6. RL 임계값 적응 (기획서 9장, test)

5개 seed 평균이다.

| Method | 최종 임계값 = 0.50인 이미지 | 30 step 중 임계값이 한 번이라도 변한 이미지 | 임계값 행동 비율 |
| --- | ---: | ---: | ---: |
| DQN-Full | 0.68 | 0.32 | 0.01 |
| DQN-Threshold Only | 0.69 | 0.59 | 0.27 |
| PPO-Full | **1.00** | **0.00** | 0.00 |
| PPO-Threshold Only | 0.74 | 0.43 | 0.21 |

- **PPO-Full은 임계값을 전혀 바꾸지 않았다.** 모든 이미지에서 30 step 동안 임계값이 0.50 그대로이고, 임계값 행동도 0%다. 대신 blur σ를 0.2 근처로 낮추는 방향으로 이동했고, 그 결과가 Grid 해(σ = 0.2, τ = 0.5)와 거의 같다(PPO-Full − Grid = −0.0004).
- 최종값이 0.50이어도 DQN-Threshold Only는 이미지의 59%에서 중간에 임계값을 바꿨다. 즉 "최종값이 같다"는 사실만으로 변경이 없었다고 볼 수 없다.

## 7. 이미지별 사례 (기획서 9장)

선정 규칙: seed 평균 BF1 차이 기준 이득 상위 3, 저하 상위 3, 차이 절댓값 최소 2장. 그림의 RL 지도는 seed 42의 출력이다.

- `cases_dqn_threshold_only_vs_hed_val.png`, `cases_ppo_threshold_only_vs_hed_val.png`: Threshold-only RL − HED-Val
- `cases_dqn_full_vs_grid.png`, `cases_ppo_full_vs_grid.png`: RL-Full − HED-Val-Grid
- 선정 목록: `hed_val_results/case_selection.csv`

관찰(PPO-Threshold Only 그림 기준):
- 이득 사례(14092, 43033, 49024)와 저하 사례(108069, 164046, 112056) 모두 HED-Val과 출력이 시각적으로 거의 같다. 차이는 가는 경계 조각의 유무 수준이며 BF1 차이는 최대 0.03~0.04다.
- 모든 경우에 precision이 0.15~0.35로 낮고 recall은 0.3~0.85다. 즉 출력 경계가 GT보다 두껍고 과검출이 많다(예: 108069 호랑이, 79073 건물: 텍스처·배경 에지 과검출). 이는 어느 baseline이든 공통의 한계다.
- 이득 사례(14092, 43033, 49024)에서 PPO-Threshold Only는 임계값을 0.43~0.44로 **낮췄고**(5 seed 평균 최종값), 이 이미지들은 recall이 0.25~0.40으로 낮은 경우다. 임계값을 낮춰 놓친 경계를 더 잡은 것이 이득으로 이어졌다.
- 저하 사례(108069, 164046, 112056)도 임계값을 0.45~0.46으로 낮췄지만, 이 이미지들은 recall이 이미 0.74~0.84로 높고 precision이 낮다(0.15~0.35). 임계값을 낮추면 과검출이 늘어 BF1이 떨어졌다. 즉 PPO는 이미지에 따라 임계값을 방향별로 맞춘 것이 아니라 대부분 같은 방향(낮추기)으로 움직였다. 전체 이미지 중 최종 임계값이 0.5보다 낮은 비율은 54%, 높은 비율은 6%다.
- 성공 사례만 있는 것이 아니고, 저하 사례도 같은 규칙으로 포함했다.

## 8. 계산비용 (기획서 8장)

동일 하드웨어(Intel Core i9-14900K), CPU, PyTorch intra/inter-op 스레드 1, 방법별 별도 프로세스에서 5장 warm-up 후 test 200장 × 5회. 이미지별 5회 평균을 구한 뒤 전체 평균과 population SD를 계산했다. GT 로딩·BF1·저장은 측정 구간에서 제외했다. RL은 seed 42의 best checkpoint를 사용했다.

| Method | Latency (ms/img) | Pure post-processing (ms) | Throughput (img/s) | Peak RAM (MiB) | 1회성 비용 |
| --- | ---: | ---: | ---: | ---: | --- |
| HED-Fixed | 0.090 ± 0.004 | 0.090 | 11,062 | 394 | - |
| HED-ODS | 0.090 ± 0.005 | 0.090 | 11,070 | 393 | - |
| HED-Val | 0.088 ± 0.005 | 0.088 | 11,381 | 394 | validation 탐색 18 s |
| HED-Otsu | 0.838 ± 0.066 | 0.838 | 1,194 | 396 | - |
| HED-Val-Grid | 5.535 ± 0.084 | 5.535 | 181 | 396 | validation 탐색 648 s (28 workers) |
| DQN-Full | 212.857 ± 1.792 | 192.466 | 4.70 | 475 | 학습 평균 8,095 s (2.25 h) |
| DQN-Threshold Only | 19.655 ± 0.290 | 4.731 | 50.88 | 468 | 학습 평균 1,360 s (0.38 h) |
| PPO-Full | 204.343 ± 1.833 | 184.149 | 4.89 | 477 | 학습 평균 7,902 s (2.19 h) |
| PPO-Threshold Only | 20.804 ± 0.198 | 4.496 | 48.07 | 470 | 학습 평균 1,428 s (0.40 h) |

- Latency는 RL의 경우 환경 reset부터 30 step 정책 루프 전체이고, Pure post-processing은 그 안의 `run_postprocess` 시간만이다.
- **Peak RAM은 이 표 안에서만 비교한다.** 이전 논문 Table 12의 값(약 750~830 MiB)은 이미지 로딩 등을 포함한 다른 측정 경계이고, 이번에는 precomputed HED map을 메모리에 올려둔 프로세스 기준이라 값이 다르다.
- **학습 시간은 12개 run을 병렬로 돌린 환경에서 측정**되어 단독 실행보다 길 수 있다. Latency와 달리 단독 측정값이 아니므로 참고용이다.
- 관측된 Pareto frontier(성능 최대, 지연 최소): HED-Val(0.088 ms), HED-Fixed(0.090 ms), PPO-Threshold Only(20.8 ms). 그림: `pareto_tradeoff.png`.

## 9. 결론과 논문 반영

- 기획서 12장의 기준에 따라, **정적 방법(HED-Val, HED-Val-Grid)이 RL과 비슷하거나 더 높으므로 추가 계산비용 대비 RL의 효용은 이 설정에서 확인되지 않았다.** HED-Val-Grid까지 수행했으므로 "동일 다중 파라미터 정적 최적화보다 RL이 낫지 않다"는 점을 근거와 함께 쓸 수 있다.
- 유일하게 HED-Val을 유의하게 넘는 것은 PPO-Threshold Only(+0.0013)이지만, 그 크기는 HED-Fixed와의 차이(+0.0006) 수준이며 비용은 약 230배(0.088 → 20.8 ms)다.
- HED-ODS(0.55)는 test GT로 선택한 benchmark 참고치로 쓰고, **독립 test 비교의 기준선은 HED-Val(또는 HED-Fixed)**로 두는 것이 안전하다.
- 논문 본문 후보: Experimental Setup(HED-Val/Grid 정의, validation-test 분리), Results(Baseline 비교표, 임계값 곡선), Computational Cost(성능–지연 Pareto), Discussion(PPO가 임계값을 바꾸지 않는 점, Full이 closing을 끌 수 없는 구조적 한계, 사례 분석).

## 10. 한계

- GT는 단일 결합 PNG이며 BSDS의 복수 주석자 변동성은 반영되지 않는다(기존 RL 실험과 동일).
- 신뢰구간은 test 이미지 200장과 관측한 정책 5개 seed에 조건부이다.
- Grid는 RL이 만들 수 있는 이산 값(임계값 간격 0.05)만 탐색했다. HED-Val은 0.01 간격이라 RL이 접근할 수 없는 임계값(0.48)을 쓴다.
- 계산비용은 단일 장비·단일 RL seed(42)의 best checkpoint 측정이다. seed 간 지연 차이는 측정하지 않았다.
- Full 파이프라인의 closing 최소 커널(3×3)은 설계상 끌 수 없어, Grid와 RL-Full은 순수 임계값 해보다 구조적으로 불리하다.

## 11. 재현

```powershell
& ".venv/Scripts/python.exe" .\scripts\hed_val_baseline.py          # HED-Val 탐색 + HED-Fixed/ODS 재평가 (수 분)
& ".venv/Scripts/python.exe" .\scripts\hed_val_grid.py --workers 28  # HED-Val-Grid 전수 탐색 (약 11분, 28 workers)
& ".venv/Scripts/python.exe" .\scripts\benchmark_baselines.py        # 계산비용 (단독 실행, 약 20분)
& ".venv/Scripts/python.exe" .\scripts\compare_baselines.py          # 통계, 그림, 리포트
& ".venv/Scripts/python.exe" -m pytest tests                         # 29개 테스트
```

산출물은 `runs/hed_val/`에 생성되며 요약본을 `docs/hed_val_results/`에 두었다. Test 이진 맵(`*_binary_maps/`)은 용량 때문에 저장소에 올리지 않았다.
