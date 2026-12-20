# UATN-v2 최종 실험 보고

## 1. 연구 배경과 교수 피드백 반영

작은 테스트 배치와 국소 클래스 쏠림이 동시에 나타날 때, Source BN 통계와 현재 테스트 통계를 신뢰도에 따라 보간하는 방법을 평가했다. 교수 피드백에 따라 단순 보간 자체가 아니라 **현재 통계의 신뢰도를 어떻게 추정할 것인가**를 핵심 질문으로 두었다. 모든 비교는 기존 NEU 체크포인트, 테스트 분할, 손상, 스트림 순서와 평가 코드를 그대로 사용했다.

## 2. 기존 UATN의 실패 원인

기존 UATN은 현재 배치의 source-model hard pseudo-label 분포 엔트로피를 class reliability로 사용했다. 따라서 B=1에서는 pseudo-label이 항상 한 클래스뿐이고 다양성이 구조적으로 0이었다. 배치 신뢰도도 `1-exp(-B/16)`으로 작으므로, B=1에서 테스트 통계 가중치(alpha)가 평균 0.0150에 그쳤다. 이는 실제 클래스 집중과 단일 관측 때문에 다양성을 측정할 수 없는 경우를 구분하지 못한 것이다.

## 3. UATN-v2 변경점

UATN-v2는 현재 배치 대신 최근 N개 sample의 source-model pseudo-label을 FIFO로 저장하고, 그 히스토그램의 정규화 엔트로피를 class reliability로 사용한다. 나머지 shift score, batch reliability, 혼합계수와 분산 보정은 기존 UATN과 동일하다.

- 사전 파일럿 후보: N=16, 32
- 파일럿 범위: seed 11, 손상 2종, severity 5, B=1/4, balanced/Dirichlet 0.1
- 선택: N=32. 동일한 8개 조건 평균 balanced accuracy가 N=16의 34.53%보다 0.31%p 높은 34.83%였다.
- 추가 탐색 없이 N=32를 고정했다.

## 4. NEU 실험 설정

- 데이터: 기존 NEU-CLS-64 6-class 분할(학습 1,350 / 평가 450)
- 기존 체크포인트: seed 11, 22, 33 재사용; 추가 학습 없음
- 손상: Gaussian noise, brightness; severity 3/5
- batch: 1, 4
- 스트림: balanced, Dirichlet 0.1 (chunk 64)
- 비교: Source BN, TBN, shift-only, 기존 UATN, UATN-v2
- 지표: balanced accuracy의 전체 손상 평균, seed별 하위 10% 평균, 스트레스 최솟값
- 스트레스 조건: 손상 입력, B≤4, Dirichlet 0.1

기존 네 방법은 보존된 `neu_pilot.csv`에서 재사용했고 UATN-v2만 동일 그리드에서 새로 실행했다. TTN/TEMA는 기존 파일에 보존되어 있으나 이번 핵심 5방법 비교를 위해 비싼 계산을 반복하지 않았다. 기존 TTN/TEMA 수치는 경량 CPU 구현 결과이며 원 논문의 완전 재현으로 해석하지 않는다.

## 5. NEU 결과

| 방법 | 손상 조건 평균 | 하위 10% | 스트레스 최솟값 |
|---|---:|---:|---:|
| shift-only | 45.64% | 30.93% | 30.52% |
| UATN-v2 | 45.54% | 30.59% | 30.22% |
| 기존 UATN | 43.78% | 29.19% | 29.19% |
| Source BN | 41.24% | 29.26% | 29.26% |
| TBN | 28.94% | 16.59% | 16.59% |

UATN-v2는 기존 UATN 대비 손상 조건 평균 +1.76%p, 하위 10% +1.40%p, 스트레스 최솟값 +1.03%p 개선했다. Source BN 대비로도 각각 +4.30%p, +1.33%p, +0.96%p였다. 그러나 shift-only 대비 평균 -0.10%p, 하위 10% -0.34%p, 스트레스 최솟값 -0.30%p로 근소하게 낮았다. seed가 3개뿐이어서 유의성 검정은 보고하지 않았다.

### Failure mode 완화 확인

스트레스 조건의 B=1에서 기존 UATN의 pseudo-label diversity는 0, 평균 alpha는 0.0150이었다. UATN-v2는 rolling diversity 0.4286, 평균 alpha 0.0931로 증가했다. 같은 조건의 평균 balanced accuracy도 41.54%에서 43.30%로 +1.76%p 상승했다. 즉 rolling history가 B=1에서도 여러 최근 관측을 사용해 단일 관측과 실제 클래스 집중을 구분하면서, 지나친 테스트 통계 억제를 완화했다.

다만 clean B=1 balanced stream에서는 UATN-v2가 87.04%로 기존 UATN 93.56%보다 낮았다. rolling 신뢰도가 높아지면 손상이 없는 경우에도 불필요한 테스트 통계 반영이 늘 수 있다는 trade-off다.

![NEU UATN-v2 비교](../results/uatn_v2_neu_tail.png)

## 6. CIFAR-10-C 실행 여부

공식 CIFAR-10-C `.npy` 배열과 full 실험용 대응 체크포인트가 로컬에 없었다. 공식 데이터 대신 합성 손상을 사용하거나 새 모델을 급히 학습하면 NEU와 동일 조건의 제한적 확증 실험이라는 목적에서 벗어나므로 실행하지 않았다. 향후 공식 배열과 사전 고정 체크포인트를 확보한 뒤 corruption 4종, severity 1/3/5, batch 1/4/16의 사전 정의 조건으로 확인해야 한다.

## 7. 한계

- N 선택은 독립적인 확증 세트가 아닌 작은 seed-11 파일럿에 근거한다.
- 독립 학습 seed가 3개라 통계적 결론을 내리기 어렵다.
- rolling window는 초기 구간과 클래스 전환에서 과거 예측의 영향을 받는다.
- pseudo-label 오류가 rolling reliability에 누적될 수 있다.
- clean 성능 저하를 막는 별도 gate는 이번 최소 수정 범위에 넣지 않았다.

## 8. 최종 결론

UATN-v2는 B=1에서 class reliability가 항상 0이 되는 기존 실패 원인을 직접 수정했고, alpha와 NEU 손상 성능이 모두 예상 방향으로 회복됐다. 따라서 **실패 원인 분석 → 최소 수정 → 동일 조건 재검증**의 공학적 서사는 성립한다. 다만 shift-only를 일관되게 이기지는 못했고 clean B=1 성능 저하가 있어, 최종 주장은 “rolling diversity가 기존 UATN의 과도한 보수성을 완화했다”로 제한하는 것이 정확하다.

