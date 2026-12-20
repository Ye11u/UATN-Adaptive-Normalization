# 데이터 확보 및 재현

원본 데이터셋은 각 배포처에서 확보한다. 이 저장소에는 연구에 사용한 결과 CSV 및 기존 모델 체크포인트를 포함한다.

## NEU 표면 결함 데이터

1. [Northeastern University 공식 데이터 배포 페이지](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)에서 **NEU-CLS-64** ZIP을 확보한다. 데이터 배포처의 이용 조건을 확인한다.
2. ZIP 파일을 압축 해제하지 않고 이 폴더의 `NEU-CLS-64.zip`으로 저장한다.
3. 원 실험의 파일 SHA-256과 대조한다.

```text
309EF612A429D1522E80B4D2FCD03D7256A36612C3F91EF0EC264ACC5FC8E141
```

Windows PowerShell에서는 `Get-FileHash data/NEU-CLS-64.zip -Algorithm SHA256`으로 확인할 수 있다.

`adaptive_norm/data.py`는 ZIP 내 6개 클래스(crazing, inclusion, patches, pitted surface, rolled-in scale, scratches)에서 클래스당 300장을 고정 seed로 선택한다. 다른 3개 결함 클래스는 제외한다. 학습/평가 분할은 각각 1,350/450장이며, 32×32 흑백 영상의 채널을 3개로 복제한다.

## Digits

[scikit-learn의 load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)는 라이브러리 내장 데이터를 사용하므로 별도 다운로드가 필요하지 않다.

## CIFAR-10 및 CIFAR-10-C

`configs/quick.yaml`의 일반 CIFAR-10은 torchvision으로 다운로드한다. 공식 CIFAR-10-C 배열은 [Zenodo 배포본](https://zenodo.org/records/2535967)에서 확보한 뒤 `data/CIFAR-10-C/`에 압축 해제한다. 공식 CIFAR-10-C에 대한 확증 실험은 미실행 상태이다.
