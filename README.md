# 소규모·불균형 테스트 환경에서의 적응형 정규화 연구

**UATN (Uncertainty-Aware Test-Time Normalization) · 산업공학종합설계**

제조 비전 검사에서 분포 변화와 소배치·클래스 불균형이 동시에 발생할 때, Batch Normalization의 Source/Test 통계를 신뢰도에 따라 보간하는 방법을 연구하였다. NEU 철강 표면 결함 데이터에서 UATN-v1~v3를 동일 조건으로 비교했으며, 손상 환경 적응을 우선하여 **UATN-v2를 최종 제안 방법**으로 선정하였다.

## 연구 과정

TTN의 Shift 기반 보간, NOTE의 시간적 상관관계, TEMA의 시간 통계 활용을 검토하고, 교수 피드백을 반영하여 Test 통계 자체의 신뢰도를 고려하는 방식으로 발전시켰다.

| 단계 | 핵심 방법 | 관찰 결과 |
| --- | --- | --- |
| 초기 탐색 | Shift-only, TBN 등 비교 및 파일럿 | 소배치 통계 신뢰도 문제 확인 |
| UATN-v1 | 현재 배치 pseudo-label 다양성 | B=1에서 다양성이 항상 0 |
| UATN-v2 | 최근 32개 pseudo-label의 rolling history | 손상 적응 개선, clean 성능 저하 |
| UATN-v3 | v2 + 층별 Shift Gate | clean 성능 회복, 손상 적응 감소 |

각 BN 층의 보간 통계와 테스트 가중치는 다음과 같다.

$$
\mu_{mix}=(1-\alpha)\mu_s+\alpha\mu_t
$$

$$
\sigma_{mix}^2=(1-\alpha)\sigma_s^2+\alpha\sigma_t^2+\alpha(1-\alpha)(\mu_s-\mu_t)^2
$$

$$
\alpha=\operatorname{clip}\left(s\left[0.5(1-e^{-B/16})+0.5\frac{H(p)}{\log K}\right],0,1\right)
$$

$s$는 Source/Test 통계 차이로 계산한 Shift score, $B$는 배치 크기, $K$는 클래스 수, $p$는 Source 모델의 예측 클래스 분포이다. v1은 현재 배치, v2는 최근 32개 관측으로 $p$를 계산하며, v3는 층별 $s\leq0.5404796361923214$이면 $\alpha=0$을 적용한다. v3 임계값은 Source clean 학습 분할에서 수집한 24,300개 층별 점수의 95백분위수로 고정했다. Target label은 적응 계수 계산에 사용하지 않았다.

구현은 [normalization.py](adaptive_norm/normalization.py)와 [evaluate.py](evaluate.py)를 참조한다.

## 실험 결과

NEU 동일 조건에서 3개 seed로 측정한 Balanced Accuracy(%)이다.

| 방법 | Clean B=1 | Corrupted mean | Bottom 10% | Stress minimum |
| --- | ---: | ---: | ---: | ---: |
| Source BN | 93.70 | 41.24 | 29.26 | 29.26 |
| TBN | 16.67 | 28.94 | 16.59 | 16.59 |
| Shift-only | 61.11 | 45.64 | 30.93 | 30.52 |
| UATN-v1 | 93.56 | 43.78 | 29.19 | 29.19 |
| **UATN-v2** | **87.04** | **45.54** | **30.59** | **30.22** |
| UATN-v3 | 92.67 | 41.29 | 28.00 | 27.85 |

Bottom 10%는 seed별 손상 조건 하위 10%의 평균, Stress minimum은 손상·B≤4·Dirichlet 0.1 조건의 seed별 최솟값을 평균한 값이다. Clean은 B=1 shuffled 조건이다.

![Clean 및 손상 평균 비교](results/uatn_v3_clean_vs_corrupted.png)

v2는 v1 대비 손상 평균 +1.76%p, 하위 10% +1.40%p, 스트레스 최솟값 +1.03%p를 기록했다. v3는 v2 대비 clean을 +5.63%p 회복했으나 손상 평균이 −4.25%p 감소하였다. Shift-only 대비 일관된 우위는 확인되지 않았다.

- [v2 결과 CSV](results/uatn_v2_neu_results.csv) · [v3 결과 CSV](results/uatn_v3_neu_results.csv) · [하위 성능 그래프](results/uatn_v3_neu_tail.png)
- [초기 파일럿](docs/pilot_experiment.md) · [v2 실험 기록](docs/v2_experiment.md) · [v3 실험 기록](docs/v3_experiment.md)

## 데이터 및 환경

| 항목 | Digits 파일럿 | NEU 핵심 실험 |
| --- | --- | --- |
| 데이터 | load_digits, 10개 클래스 | NEU-CLS-64, 6개 결함 클래스 |
| 학습 / 평가 | 1,347 / 450장 | 1,350 / 450장 |
| 입력 | 16×16 | 32×32 |
| 합성 손상 | Gaussian noise, brightness, contrast | Gaussian noise, brightness |
| 배치 크기 | 1, 4, 16 | 1, 4 |

공통 조건은 75:25 stratified split(seed 730), SmallCifarCNN(width 12), 12 epoch, severity 3/5, shuffled 및 Dirichlet 0.1(chunk 64), seed 11/22/33이다. 원 실험 환경은 Python 3.13.5, PyTorch 2.8.0 CPU, torchvision 0.23.0, scikit-learn 1.7.2이다.

[NEU 공식 배포 페이지](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)에서 이용 조건을 확인하고 NEU-CLS-64 ZIP을 확보한 뒤 저장소 루트에 `data/` 폴더를 만들어 `data/NEU-CLS-64.zip`으로 저장한다. 원 실험 ZIP SHA-256은 `309EF612A429D1522E80B4D2FCD03D7256A36612C3F91EF0EC264ACC5FC8E141`이며 클래스당 300장을 고정 seed 1401로 선택한다. Digits는 scikit-learn 내장 데이터이다. 원본 데이터는 재배포 권한이 확인되지 않아 공식 배포처를 안내한다.

## 설치 및 재현

저장소 루트에서 실행한다 (Windows PowerShell 기준).

```powershell
git clone https://github.com/Ye11u/UATN-Adaptive-Normalization.git
cd UATN-Adaptive-Normalization
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reproduction.txt
python -m pytest tests -q
```

기존 체크포인트로 NEU v1·v2·v3를 평가하고 새 결과를 `reproduced/`에 저장한다.

```powershell
python evaluate.py --config configs/neu_pilot.yaml --methods source tbn shift_only uncertainty_aware --output reproduced/v1.csv
python evaluate.py --config configs/uatn_v2_neu.yaml --output reproduced/v2.csv
python calibrate_shift_gate.py --config configs/uatn_v3_neu.yaml --output reproduced/calibration.json
python evaluate.py --config configs/uatn_v3_neu.yaml --output reproduced/v3.csv
python analyze.py --results reproduced/v1.csv reproduced/v2.csv reproduced/v3.csv --ours uatn_v3 --stress-only --output reproduced/summary.md --figure reproduced/tail.png
```

v3는 기존 설정에 고정된 임계값을 사용한다. `results/`에는 원래의 실측 결과가 보존되어 있다. `prepare_v3_results.py`의 기존 그래프 재생성은 별도 복사본에서 실행한다.

<details>
<summary>초기 파일럿·재학습 및 후속 실험 명령</summary>

재학습 명령은 기존 checkpoint 경로를 덮어쓰므로 별도 작업 복사본에서 실행한다.

```powershell
python train.py --config configs/digits_pilot.yaml --all-seeds
python train.py --config configs/neu_pilot.yaml --all-seeds
python evaluate.py --config configs/digits_pilot.yaml --output reproduced/digits_pilot.csv
python analyze.py --results reproduced/digits_pilot.csv --stress-only --output reproduced/digits_summary.md --figure reproduced/digits_tail.png
python evaluate.py --config configs/neu_pilot.yaml --output reproduced/neu_pilot.csv
python evaluate.py --config configs/neu_pilot.yaml --methods ttn --output reproduced/neu_ttn.csv
python analyze.py --results reproduced/neu_pilot.csv reproduced/neu_ttn.csv --stress-only --output reproduced/neu_summary.md --figure reproduced/neu_tail.png
python evaluate.py --config configs/uatn_v2_neu_pilot.yaml --output reproduced/window16.csv
python evaluate.py --config configs/uatn_v2_neu_pilot_w32.yaml --output reproduced/window32.csv
```

v2의 제한된 파일럿에서 window 16과 32를 비교해 32를 고정하였다. 공식 CIFAR-10-C 확증 실험용 설정은 `configs/full_cpu.yaml`, `configs/ablation_cpu.yaml`이다. 공식 [데이터 배포본](https://zenodo.org/records/2535967)은 `data/CIFAR-10-C/`에 압축 해제할 수 있다. 해당 확증 실험은 미실행이다.

</details>

## 저장소 구조

| 경로 | 내용 |
| --- | --- |
| `adaptive_norm/` | 모델·데이터·정규화·평가 모듈 |
| `configs/` | 초기 실험 및 v1~v3 설정 |
| `checkpoints/` | 학습된 모델 |
| `results/` | 실제 결과 CSV, 그래프, calibration |
| `docs/` | 파일럿·v2·v3 연구 기록 |
| `tests/` | 동작 검증 |
| `train.py`, `evaluate.py`, `analyze.py` | 학습·평가·집계 실행 |

## 결론 및 한계

v2의 rolling history는 B=1에서 현재 배치 다양성이 0으로 제한되는 문제를 완화했고, v3는 정상 성능 보호와 손상 적응 간의 상충 관계를 확인하였다. 독립 seed 3개와 NEU 합성 손상에 한정되며, v3는 Source 학습 분할로 calibration을 수행했다. 실제 설비 스트림과 공식 CIFAR-10-C 실험은 후속 검증 과제로 남는다. TTN/TEMA는 경량 CPU 비교 구현이다.

## 참고문헌

1. Ioffe & Szegedy (2015). [Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html), ICML.
2. Lim et al. (2023). [TTN](https://arxiv.org/abs/2302.05155), ICLR.
3. Gong et al. (2022). [NOTE](https://arxiv.org/abs/2208.05117), NeurIPS.
4. Su et al. (2024). [Unraveling Batch Normalization for Realistic Test-Time Adaptation](https://arxiv.org/abs/2312.09486), AAAI.
5. Hendrycks & Dietterich (2019). [CIFAR-10-C 배포](https://zenodo.org/records/2535967), ICLR.
