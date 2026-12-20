# 소규모·불균형 테스트 환경에서의 적응형 정규화 연구

**Uncertainty-Aware Test-Time Normalization (UATN)** · 산업공학종합설계

제조 비전 검사에서 입력 분포가 달라지고 특정 결함이 연속적으로 유입될 때, Batch Normalization(BN)의 학습 통계와 현재 테스트 통계 사이의 보간을 어떻게 조절할지 검토한 연구이다. NEU 철강 표면 결함 데이터에서 UATN-v1, v2, v3를 단계적으로 설계하고 동일한 실험 조건에서 검증하였다.

최종 제안 방법은 **UATN-v2**이다. v1의 B=1 다양성 추정 문제를 완화하여 손상 평균 Balanced Accuracy를 43.78%에서 45.54%로 개선했다. v3는 정상 입력에서 성능을 회복했으나 손상 환경 성능을 감소시켰다. Shift-only와 비교한 일관된 우위는 확인되지 않았다.

## 1. 연구 배경 및 발전 과정

Source BN은 학습 중 추정한 통계를 유지하므로 분포 변화에 취약할 수 있다. Test BN(TBN)은 현재 배치 통계를 사용하지만 소배치와 클래스가 집중된 스트림에서는 통계 추정이 불안정해질 수 있다.

기존 연구 TTN은 도메인 변화에 따른 Source/Test 통계 보간을, NOTE는 시간적으로 상관된 입력 조건에서의 적응을, TEMA는 시간적 통계 활용을 다룬다. 교수 피드백을 반영하여 초기 Shift 기반 보간 구상에 현재 Test 통계 자체의 신뢰도 추정을 추가했다.

| 연구 단계 | 주요 변경 | 실험에서 확인한 내용 |
| --- | --- | --- |
| 초기 탐색 | Digits 및 NEU 파일럿, baseline 및 ablation 비교 | 소배치에서 v1의 다양성 추정이 과도하게 보수적 |
| UATN-v1 | 배치 크기와 현재 배치 pseudo-label 다양성 | B=1에서 다양성이 구조적으로 0 |
| UATN-v2 | 최근 32개 pseudo-label의 FIFO history | 손상 적응 개선, clean B=1 성능 저하 |
| UATN-v3 | source-derived 층별 Shift Gate | clean 회복, 손상 적응 제한 |

## 2. 핵심 이론과 구현

각 BN 층에서 Source 평균과 분산을 각각 $\mu_s,\sigma_s^2$, 현재 배치 평균과 분산을 $\mu_t,\sigma_t^2$라고 하면, 구현의 혼합 통계는 다음과 같다.

$$
\mu_{mix}=(1-\alpha)\mu_s+\alpha\mu_t
$$

$$
\sigma_{mix}^2=(1-\alpha)\sigma_s^2+\alpha\sigma_t^2+\alpha(1-\alpha)(\mu_s-\mu_t)^2
$$

층별 채널 평균을 $\operatorname{avg}$, 수치 안정화 상수를 $\epsilon$이라 하면 Shift score는 아래와 같이 계산한다.

$$
d=\frac{1}{2}\left[\operatorname{avg}\left(\frac{(\mu_t-\mu_s)^2}{\sigma_s^2+\epsilon}\right)+\operatorname{avg}\left(\frac{(\sigma_t^2-\sigma_s^2)^2}{(\sigma_s^2)^2+\epsilon}\right)\right],\quad s=1-e^{-d/\tau}
$$

배치 신뢰도 $r_b=1-e^{-B/16}$, 클래스 신뢰도 $r_c=H(p)/\log K$를 이용해 $r=0.5r_b+0.5r_c$와 $\alpha=\operatorname{clip}(s r,0,1)$을 계산한다. $K$는 클래스 수이며 $p$는 Source BN으로 추론한 hard pseudo-label의 분포이다. NEU 설정의 $\tau$와 최대 $\alpha$는 모두 1이다.

- **v1** (`uncertainty_aware`)은 현재 배치에서 $p$를 계산한다.
- **v2** (`uatn_v2`)는 앞선 관측을 포함한 최근 32개 pseudo-label에서 $p$를 계산한다. seed 11의 제한된 8조건 파일럿에서 N=16의 34.53%와 N=32의 34.83%를 비교해 N=32를 고정했다.
- **v3** (`uatn_v3`)는 v2의 식을 유지하며 각 층의 $s$가 0.5404796361923214 이하일 경우 $\alpha=0$을 적용한다. 임계값은 Source 학습 split의 정상 입력을 B=1로 통과시켜 얻은 24,300개 v2 층별 Shift score의 95백분위수이다. 계산에는 Target label과 성능을 사용하지 않았다.

Source running statistics와 affine parameter는 고정한다. 평가 정답은 실험용 스트림 순서 생성과 성능 산출에 사용되며, UATN의 적응 계수 계산에는 전달하지 않는다. 구현은 [normalization.py](adaptive_norm/normalization.py)와 [evaluate.py](evaluate.py)를 참조한다.

## 3. 데이터셋과 실험 환경

| 항목 | Digits 파일럿 | NEU 핵심 실험 |
| --- | --- | --- |
| 데이터 | scikit-learn load_digits, 10개 클래스 | NEU-CLS-64, 6개 결함 클래스 |
| 학습 / 평가 | 1,347 / 450장 | 1,350 / 450장 |
| 입력 | 16×16, 흑백 3채널 복제 | 32×32, 흑백 3채널 복제 |
| 손상 | Gaussian noise, brightness, contrast | Gaussian noise, brightness |
| Severity | 3, 5 (clean 0) | 3, 5 (clean 0) |
| 배치 크기 | 1, 4, 16 | 1, 4 |
| 스트림 | shuffled, Dirichlet 0.1 | shuffled, Dirichlet 0.1 |
| 독립 seed | 11, 22, 33 | 11, 22, 33 |

동일한 경량 CNN(SmallCifarCNN, width=12), 75:25 stratified split(seed 730), 12 epoch를 사용했다. NEU는 클래스당 300장을 seed 1401로 선택한다. 불균형 스트림은 64개 단위로 국소 클래스 집중도를 조절하며 모든 표본을 한 번씩 사용한다. 손상은 코드에서 생성하는 합성 변화이다.

원 실험 환경은 Windows, Intel Core Ultra 7 255H, Python 3.13.5, CPU PyTorch 2.8.0, torchvision 0.23.0, scikit-learn 1.7.2이다. 각 seed에서는 동일한 체크포인트와 스트림을 비교 방법들이 공유한다.

데이터 원본의 공개 재배포 권한은 확인되지 않아 다운로드 안내와 검증용 해시를 제공한다. [데이터 준비 안내](data/README.md)

## 4. 저장소 구성

```text
.
├── adaptive_norm/              # 모델, 데이터, 정규화, TTN/TEMA, 평가지표
├── configs/                    # 파일럿·v1/v2/v3·확증 계획 설정
├── checkpoints/                # 기존 학습 체크포인트
├── data/                       # 데이터 확보 방법 및 체크섬
├── results/                    # 기존 CSV, 분석표, 그래프, calibration 기록
├── reports/                    # 공개용 최종 연구보고서 PDF
├── archive/                    # 초기 Digits/NEU 자동 집계
├── tests/                      # 검증 테스트
├── train.py                    # Source 모델 학습
├── evaluate.py                 # baseline 및 UATN-v1/v2/v3 평가
├── calibrate_shift_gate.py     # v3 source-only calibration
├── prepare_v3_results.py       # 기존 v2 + 새 v3 결과 합산 및 시각화
├── analyze.py                  # 동일 조건 검증, 통계 집계 및 시각화
├── PILOT_REPORT.md             # 초기 파일럿 보고
├── FINAL_REPORT_UATN_V2.md
├── FINAL_REPORT_UATN_V3.md
├── RUN_SUMMARY_UATN_V2.md
├── RUN_SUMMARY_UATN_V3.md
└── requirements.txt
```

## 5. 설치 및 실험 재현

Git 및 Python 3.13을 준비하고 저장소 루트에서 아래 명령을 실행한다. CPU PyTorch 설치 예시는 원 실험 버전에 해당한다.

```powershell
git clone https://github.com/Ye11u/UATN-Adaptive-Normalization.git
cd UATN-Adaptive-Normalization
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Linux/macOS에서는 `source .venv/bin/activate`를 사용한다. 운영체제별 동일 버전 제공 여부를 확인한다. 현재 requirements는 기존 호환 범위를 보존하며 [검증 환경 버전](requirements-reproduction.txt)으로 상세 재현 환경을 확인할 수 있다.

아래 명령은 `reproduced/`에 새 평가 결과를 저장한다. 공개된 연구 원자료 `results/`는 원 실험의 보존본이다. 체크포인트가 있다면 학습 단계는 생략 가능하다.

### 5.1 초기 Digits/NEU 파일럿 및 v1

NEU ZIP을 `data/NEU-CLS-64.zip`에 둔 후 실행한다. Source 모델을 처음부터 재학습할 때는 아래 학습 명령을 별도 작업 복사본에서 실행한다. 학습 명령은 설정 파일의 체크포인트 경로에 모델을 저장한다.

```powershell
python train.py --config configs/digits_pilot.yaml --all-seeds
python train.py --config configs/neu_pilot.yaml --all-seeds
```

원 체크포인트로 평가할 경우 바로 다음 명령을 실행한다.

```powershell
python evaluate.py --config configs/digits_pilot.yaml --output reproduced/digits_pilot.csv
python analyze.py --results reproduced/digits_pilot.csv --stress-only --output reproduced/digits_summary.md --figure reproduced/digits_tail.png

python evaluate.py --config configs/neu_pilot.yaml --output reproduced/neu_pilot.csv
python evaluate.py --config configs/neu_pilot.yaml --methods ttn --output reproduced/neu_ttn.csv
python analyze.py --results reproduced/neu_pilot.csv reproduced/neu_ttn.csv --stress-only --output reproduced/neu_summary.md --figure reproduced/neu_tail.png
```

NEU 파일럿 설정에는 `source`, `tbn`, `fixed`, `shift_only`, `uncertainty_aware`(v1), `bias_variance`, `tema`가 포함된다. TTN은 별도 명령으로 Source 데이터 후학습을 수행한다.

### 5.2 UATN-v2

N=16 및 32의 제한 파일럿, 그리고 기존과 같은 전체 NEU 그리드를 평가한다.

```powershell
python evaluate.py --config configs/uatn_v2_neu_pilot.yaml --output reproduced/uatn_v2_neu_window16_pilot.csv
python evaluate.py --config configs/uatn_v2_neu_pilot_w32.yaml --output reproduced/uatn_v2_neu_window32_pilot.csv
python evaluate.py --config configs/uatn_v2_neu.yaml --output reproduced/uatn_v2_neu_new_rows.csv
```

기존 평가 CSV 또는 위 v1 재평가 파일에서 Source BN/TBN/Shift-only/v1을 추출하고 v2 행을 합친다. 다음 예시는 보존본과 새 평가를 합산하는 원 연구의 방식이다.

```powershell
python -c "import pandas as pd; a=pd.read_csv('results/neu_pilot.csv'); b=pd.read_csv('reproduced/uatn_v2_neu_new_rows.csv'); pd.concat([a[a.method.isin(['source','tbn','shift_only','uncertainty_aware'])],b],ignore_index=True).to_csv('reproduced/uatn_v2_neu_results.csv',index=False)"
python analyze.py --results reproduced/uatn_v2_neu_results.csv --ours uatn_v2 --stress-only --output reproduced/uatn_v2_neu_summary.md --figure reproduced/uatn_v2_neu_tail.png
```

### 5.3 UATN-v3

Source calibration은 한 번 수행하며, 보존된 `configs/uatn_v3_neu.yaml`에는 실제 실험에 사용한 임계값이 기록되어 있다. 재실행 시 계산된 calibration 값은 별도 JSON으로 보관하고, 새로운 Target 성능에 맞춰 임계값을 조절하지 않는다.

```powershell
python calibrate_shift_gate.py --config configs/uatn_v3_neu.yaml --output reproduced/uatn_v3_shift_calibration.json
python evaluate.py --config configs/uatn_v3_neu.yaml --output reproduced/uatn_v3_neu_new_rows.csv
python -c "import pandas as pd; a=pd.read_csv('results/uatn_v2_neu_results.csv'); b=pd.read_csv('reproduced/uatn_v3_neu_new_rows.csv'); pd.concat([a[a.method.isin(['source','shift_only','uncertainty_aware','uatn_v2'])],b],ignore_index=True).to_csv('reproduced/uatn_v3_neu_results.csv',index=False)"
python analyze.py --results reproduced/uatn_v3_neu_results.csv --ours uatn_v3 --stress-only --output reproduced/uatn_v3_neu_summary.md --figure reproduced/uatn_v3_neu_tail.png
```

기존 `prepare_v3_results.py`는 `results/`의 v2 결과와 v3 신규 행을 읽어 결합 CSV 및 clean/corrupted 그래프를 생성한다. 이 스크립트는 `results/` 아래 같은 이름의 파일을 저장하므로 그래프까지 재생성할 경우 별도 작업 복사본에서 원하는 v3 CSV를 배치한 후 `python prepare_v3_results.py`를 실행한다.

### 5.4 확증 실험 계획 (미실행)

`configs/quick.yaml`은 CIFAR-10 합성 손상 예비 실행 설정이다. `configs/full_cpu.yaml`, `configs/ablation_cpu.yaml`은 공식 CIFAR-10-C 확증 실험 계획이다. 공식 평가 배열 및 full 대응 체크포인트 미확보로 본 보고서에는 공식 CIFAR-10-C 결과가 없다.

## 6. 주요 실측 결과

NEU 동일 조건 실험의 Balanced Accuracy(%)이다. 손상 평균은 모든 corrupted 조건의 평균, Bottom 10%는 seed별 손상 조건 하위 10%(올림)의 평균, Stress minimum은 손상·B≤4·Dirichlet 0.1 조건의 seed별 최솟값을 평균한 값이다. Clean B=1은 shuffled 조건의 seed 평균이다.

| 방법 | Clean B=1 | Corrupted mean | Bottom 10% | Stress minimum |
| --- | ---: | ---: | ---: | ---: |
| Source BN | 93.70 | 41.24 | 29.26 | 29.26 |
| TBN | 16.67 | 28.94 | 16.59 | 16.59 |
| Shift-only | 61.11 | 45.64 | 30.93 | 30.52 |
| UATN-v1 | 93.56 | 43.78 | 29.19 | 29.19 |
| **UATN-v2** | 87.04 | 45.54 | 30.59 | 30.22 |
| UATN-v3 | 92.67 | 41.29 | 28.00 | 27.85 |

출처는 [v2 비교 CSV](results/uatn_v2_neu_results.csv), [v3 비교 CSV](results/uatn_v3_neu_results.csv), [v3 자동 집계](results/uatn_v3_neu_summary.md)이다. 제출 PDF에서는 v3 Bottom 10%가 미확인으로 표시되어 있으며, 위 표의 28.00%는 기존 v3 원자료 및 자동 집계에서 확인된 값이다.

![v2와 v3를 포함한 정상 및 손상 성능 비교](results/uatn_v3_clean_vs_corrupted.png)

![NEU 하위 성능 비교](results/uatn_v3_neu_tail.png)

B=1 스트레스 조건에서 v1의 평균 pseudo-label 다양성은 0, 평균 $\alpha$는 0.0150이었으며 v2에서는 각각 0.4286, 0.0931로 증가하였다. v3는 v2보다 clean 성능을 +5.63%p 회복하였으나 손상 평균은 -4.25%p, Stress minimum은 -2.37%p 감소하였다.

초기 비교에서는 [Digits 파일럿](results/digits_pilot.csv), [NEU 파일럿](results/neu_pilot.csv), [TTN 경량 구현](results/neu_ttn.csv)을 사용했다.

## 7. 결론과 한계

UATN-v2의 rolling history는 단일 관측의 다양성 부족으로 테스트 통계가 과도하게 억제되던 문제를 완화했다. 소규모 손상 환경 적응을 우선한 연구 목표에 따라 v2를 최종 제안으로 선택하였다. v3 실험은 사전 고정한 hard gate가 정상 성능을 보호하는 동시에 손상 적응까지 제한할 수 있음을 보여준다.

- 독립 학습 seed가 3개이며, 동일한 NEU 분할과 합성 손상에 대한 탐색 실험이다.
- N=32는 독립 확증 세트에서 선정하지 않았다. Rolling history에는 오분류와 이전 클래스 분포가 남을 수 있다.
- v3는 별도 source validation split 없이 기존 source 학습 split을 사용했고, 여러 BN 층의 score를 합쳐 하나의 threshold를 적용했다.
- 원본 코일·생산 배치 정보에 따른 교차 검증, 실제 설비 스트림, 추론 지연 및 공식 CIFAR-10-C 실험은 향후 검증 과제이다.
- TTN/TEMA 비교는 소형 모델용 CPU 구현 결과이다. NOTE는 문헌 검토에 포함했다.

## 8. 연구 보고서와 과정 기록

- [최종 연구보고서 PDF (공개용)](reports/UATN_final_report_public.pdf)
- [초기 실험 보고서](PILOT_REPORT.md)
- [UATN-v2 실험 결과 보고](FINAL_REPORT_UATN_V2.md) / [실행 요약](RUN_SUMMARY_UATN_V2.md)
- [UATN-v3 실험 결과 보고](FINAL_REPORT_UATN_V3.md) / [실행 요약](RUN_SUMMARY_UATN_V3.md)
- [v3 calibration 기록](results/uatn_v3_shift_calibration.json)
- [원본 자료 및 연구 산출물 안내](reports/README.md)

## 9. 참고문헌

1. Ioffe, S. & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML. [논문](https://proceedings.mlr.press/v37/ioffe15.html)
2. Lim, H. et al. (2023). TTN: A Domain-Shift Aware Batch Normalization in Test-Time Adaptation. ICLR. [논문](https://arxiv.org/abs/2302.05155)
3. Gong, T. et al. (2022). NOTE: Robust Continual Test-time Adaptation Against Temporal Correlation. NeurIPS. [논문](https://arxiv.org/abs/2208.05117)
4. Su, Z. et al. (2024). Unraveling Batch Normalization for Realistic Test-Time Adaptation. AAAI. [논문](https://arxiv.org/abs/2312.09486) · [TEMA 저자 코드](https://github.com/kiwi12138/RealisticTTA)
5. Hendrycks, D. & Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR. [CIFAR-10-C 배포](https://zenodo.org/records/2535967)
6. [NEU 공식 데이터 배포 페이지](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)
7. [scikit-learn load_digits 데이터 문서](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
