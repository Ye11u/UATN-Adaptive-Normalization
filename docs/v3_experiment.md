# UATN-v3 최종 실험 보고

## 1. 연구 흐름과 질문

단순 source/test 통계 보간에서 출발해 reliability를 반영한 UATN-v1을 만들었으나, 현재 배치의 pseudo-label 다양성은 B=1에서 항상 0이 되는 문제가 있었다. UATN-v2는 최근 32개 pseudo-label의 rolling history를 사용해 이 문제를 줄였고, NEU 손상 조건 성능을 회복했다. 그러나 clean B=1 balanced accuracy가 v1 93.56%에서 v2 87.04%로 낮아졌다.

UATN-v3의 질문은 **실제 shift가 감지될 때만 v2를 활성화하면, 손상 성능을 크게 잃지 않으면서 clean 저하를 줄일 수 있는가**이다. 연구 범위를 넓히지 않고 v2에 shift gate 하나만 추가했다.

## 2. 최소 변경: source-derived Shift Gate

각 BN 층에서 v2 alpha를 그대로 계산한 뒤, 같은 층의 shift score가 고정 threshold 이하이면 alpha를 0으로 만들었다.

`shift <= 0.5404796362 → alpha = 0`, 그 외에는 `alpha = UATN-v2 alpha`

Threshold는 target 성능이나 target label을 보지 않고 한 번만 정했다. 세 체크포인트에 대해 NEU source-side clean training split을 B=1로 통과시키고, v2와 동일한 rolling window 32를 사용해 24,300개 층별 shift score를 수집했다. 이 분포의 95th percentile인 0.5404796362를 전체 실험 전에 고정했다. 라벨은 calibration에 사용하지 않았다. 체크포인트 학습에 사용된 source split을 재사용했다는 점은 한계이며, 별도 source validation split이 있다면 그것을 쓰는 편이 더 엄격하다.

## 3. 실험 설정

- 데이터: NEU, 기존 split·stream order·synthetic corruption 유지
- seeds: 11, 22, 33
- corruption: clean, gaussian noise, brightness
- severity: 3, 5 (clean은 0)
- batch size: 1, 4
- stream: balanced, Dirichlet 0.1
- 비교: Source BN, Shift-only, UATN-v1, UATN-v2, UATN-v3
- 기존 네 방법과 체크포인트는 재사용하고 UATN-v3 60행만 새로 계산

## 4. 핵심 결과

| 방법 | Clean B=1 balanced | Corrupted mean | Bottom 10% | Stress minimum | Corrupted alpha B=1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source BN | 93.70% | 41.24% | 29.26% | 29.26% | 0.0000 |
| Shift-only | 61.11% | 45.64% | 30.93% | 30.52% | 0.3148 |
| UATN-v1 | 93.56% | 43.78% | 29.19% | 29.19% | 0.0150 |
| UATN-v2 | 87.04% | 45.54% | 30.59% | 30.22% | 0.1037 |
| UATN-v3 | 92.67% | 41.29% | 28.00% | 27.85% | 0.0335 |

V3는 v2 대비 clean B=1을 +5.63%p 회복해 Source BN과 v1에 가까워졌다. 그러나 corrupted mean은 -4.25%p, Bottom 10%는 -2.59%p, Stress minimum은 -2.37%p 낮아졌다. 손상 B=1 alpha도 0.1037에서 0.0335로 감소했다.

Gate 개방률은 clean B=1 balanced에서 7.14%, 전체 corrupted에서 17.22%, corrupted B=1에서 21.40%였다. Clean과 corrupted 사이의 차이는 예상 방향이지만, source 95th-percentile threshold가 손상 조건에서도 너무 많은 층을 닫았다. Gate가 닫힌 앞쪽 층의 출력이 뒤쪽 층 shift에도 영향을 주므로, v3의 관측 shift score는 v2와 직접 같은 분포로 해석하지 않는다.

![핵심 분포 꼬리 비교](../results/uatn_v3_neu_tail.png)

![Clean과 손상 평균 비교](../results/uatn_v3_clean_vs_corrupted.png)

## 5. 해석과 한계

Shift gate는 clean trade-off를 줄이는 데는 성공했지만, 이번에 사전 고정한 단일 층별 threshold는 너무 보수적이었다. 따라서 연구 질문의 두 조건 중 “clean 회복”은 충족했으나 “손상 성능을 크게 훼손하지 않음”은 충족하지 못했다. 결과를 본 뒤 threshold를 다시 낮추면 target 성능 기반 튜닝이 되므로 추가 탐색하지 않았다.

한계는 (1) 별도 source validation 대신 source training split을 calibration에 재사용한 점, (2) 모든 BN 층에 하나의 pooled threshold를 적용한 점, (3) seed가 3개뿐인 점, (4) NEU synthetic corruption만 평가한 점이다. 층별 threshold나 soft gate는 후속 연구가 될 수 있지만 이번 최소 수정 범위에는 포함하지 않았다.

## 6. 최종 결론

**최종안은 UATN-v2를 유지한다.** V3는 clean B=1 저하를 87.04%에서 92.67%로 회복했지만, corrupted mean이 45.54%에서 41.29%로 떨어져 v2의 핵심 장점을 보존하지 못했다. 이번 v3는 실패를 숨기지 않고, source-derived hard gate가 clean/shift를 충분히 분리하지 못할 수 있음을 보여주는 조건부 적응 실험으로 보고한다. 최종 주장은 v2의 rolling history가 B=1의 구조적 reliability 문제를 완화했다는 데 둔다.
