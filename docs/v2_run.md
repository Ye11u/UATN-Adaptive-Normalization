# UATN-v2 실행 요약

## 실행한 작업

1. 기존 `normalization.py`, `evaluate.py`, 설정, 테스트, 중간 보고서와 결과 CSV를 점검했다.
2. 최근 pseudo-label을 저장하는 rolling class-diversity를 추가했다.
3. 단위 테스트를 추가하고 전체 7개 테스트 통과를 확인했다.
4. NEU seed 11의 제한 파일럿으로 N=16과 N=32만 비교하고 N=32를 고정했다.
5. 기존 체크포인트 3개와 기존 결과를 재사용해 UATN-v2만 전체 NEU 그리드에서 실행했다.
6. 핵심 5방법의 결과 CSV, 요약, 실제 결과 기반 그래프와 최종 보고서를 생성했다.
7. 공식 CIFAR-10-C 배열과 대응 full 체크포인트가 없어 CIFAR-10-C는 실행하지 않았다.

## 새 파일

- `configs/uatn_v2_neu_pilot.yaml`: N=16 제한 파일럿
- `configs/uatn_v2_neu_pilot_w32.yaml`: N=32 제한 파일럿
- `configs/uatn_v2_neu.yaml`: N=32 전체 NEU 평가
- `results/uatn_v2_neu_window16_pilot.csv`: N=16 파일럿 원자료
- `results/uatn_v2_neu_window32_pilot.csv`: N=32 파일럿 원자료
- `results/uatn_v2_neu_new_rows.csv`: 새로 계산한 UATN-v2 전체 행
- `results/uatn_v2_neu_results.csv`: 기존 4방법과 UATN-v2를 합친 핵심 비교 CSV
- `results/uatn_v2_neu_summary.md`: 자동 집계 결과
- `results/uatn_v2_neu_tail.png`: 평균/하위 10%/스트레스 최솟값 그래프
- `FINAL_REPORT_UATN_V2.md`: 최종 해석 보고서
- `RUN_SUMMARY_UATN_V2.md`: 이 실행 기록

## 수정한 코드

- `adaptive_norm/normalization.py`: stored label history용 diversity 함수 추가
- `evaluate.py`: `uatn_v2` 방법과 스트림별 FIFO rolling window 추가
- `analyze.py`: 비교 대상 방법을 `--ours`로 명시 가능하게 수정
- `tests/test_core.py`: B=1 단일 관측과 multi-class history 구분 테스트 추가

## 핵심 결과

- N=32 고정(제한 파일럿에서 N=16보다 평균 +0.31%p)
- 기존 UATN → UATN-v2: 평균 +1.76%p, 하위 10% +1.40%p, 스트레스 최솟값 +1.03%p
- B=1 스트레스 alpha: 0.0150 → 0.0931
- B=1 스트레스 balanced accuracy 평균: 41.54% → 43.30%
- UATN-v2는 shift-only보다 평균 -0.10%p, 스트레스 최솟값 -0.30%p
- clean B=1 balanced: 기존 UATN 93.56%, UATN-v2 87.04%

기존 파일과 수치는 덮어쓰지 않았다.
