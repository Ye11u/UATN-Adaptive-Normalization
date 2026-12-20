# UATN-v3 실행 요약

## 변경한 코드와 설정

- `adaptive_norm/normalization.py`: 기존 v2 alpha 뒤에 적용되는 `uncertainty_gated` 모드와 gate 진단값 추가
- `evaluate.py`: `uatn_v3`, rolling diversity 재사용, gate 개방률 기록 추가
- `calibrate_shift_gate.py`: label-free source-side clean shift calibration 추가
- `prepare_v3_results.py`: 기존 결과 결합과 clean-vs-corrupted 그래프 생성
- `tests/test_core.py`: threshold 아래에서는 alpha=0, 위에서는 v2 alpha 보존 여부 테스트
- `configs/uatn_v3_neu.yaml`: v3 전체 NEU 평가 설정과 고정 threshold 기록

## 실행한 작업

1. 기존 테스트와 v3 gate 테스트 실행: 8 passed
2. 세 기존 체크포인트와 source-side clean split으로 B=1 calibration 1회 실행
3. 24,300개 층별 shift score의 95th percentile `0.5404796361923214`를 고정
4. 기존 split·stream order·grid에서 UATN-v3만 60행 평가
5. 기존 Source BN, Shift-only, UATN-v1, UATN-v2 행과 결합
6. 핵심 지표와 두 결과 그래프 생성

## 생성 파일

- `configs/uatn_v3_neu.yaml`
- `results/uatn_v3_shift_calibration.json`
- `results/uatn_v3_neu_new_rows.csv`
- `results/uatn_v3_neu_results.csv`
- `results/uatn_v3_neu_summary.md`
- `results/uatn_v3_neu_tail.png`
- `results/uatn_v3_clean_vs_corrupted.png`
- `FINAL_REPORT_UATN_V3.md`
- `RUN_SUMMARY_UATN_V3.md`

## 한눈에 보는 결론

- Clean B=1 balanced: v2 87.04% → v3 92.67% (+5.63%p)
- Corrupted mean: v2 45.54% → v3 41.29% (-4.25%p)
- Bottom 10%: v2 30.59% → v3 28.00% (-2.59%p)
- Stress minimum: v2 30.22% → v3 27.85% (-2.37%p)
- Corrupted B=1 alpha: v2 0.1037 → v3 0.0335

V3는 clean 방어에는 효과가 있었지만 손상 성능 보존 기준을 충족하지 못했다. Target 결과를 보고 threshold를 재조정하지 않았으며, 최종안은 UATN-v2로 유지한다.
