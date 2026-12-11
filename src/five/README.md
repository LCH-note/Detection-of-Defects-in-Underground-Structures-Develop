# 지하구조물 결함 분할 모델 5종

공통 실험 목록은 [split.csv](split.csv)이며 각 모델의 결과를 [summary.csv](results/summary.csv)에 모았다. 실험은 RTX 4070 12 GB에서 Python 3.13.8, PyTorch 2.14.1+cu132, torchvision 0.29.1+cu132, OpenCV 5.0.0으로 실행했다. 보고서의 수치는 이 실험의 시험 결과다.

모델별 방법과 선택 근거는 [DeepLabv3+](results/deeplab/방법과_근거.md), [SegFormer-B2](results/segformer/방법과_근거.md), [U-Net++](results/unet/방법과_근거.md), [YOLOv8s-Seg](results/yolo/방법과_근거.md), [Hybrid Segmentor](results/hybrid/방법과_근거.md)에 정리했다. 각 방법의 효과를 따로 측정하는 실험은 수행하지 않았다.

## 데이터 선정과 평가 근거

- 인접 프로젝트 `../Practical_3/data`의 JPG와 폴리곤을 읽는다. 학습 파일 4,036개에서 검증·시험 원천 ID와 겹친 55개를 배제했다. 정적으로 증강된 파일을 제외하고 남은 원본 중 0바이트인 `URT020_2021_04_03_001_2914.jpg`도 제외했다. 최종 학습 원본은 균열 23장, 백태 39장, 박리·박락 71장이다. 원본마다 같은 기회를 주기 위해 학습 중 증강했다.
- 검증 40장과 시험 40장의 원천 ID를 학습 목록과 대조했다. 원천 ID는 파일명에서 증강·변환 접미사를 제거한 값이며 동일한 촬영지가 여러 분할에 있을 수 있다. 시험 정답은 프로젝트의 `실행실습/실행실습/data/unet/gt`에 있는 원본 해상도 마스크를 모든 모델에 공통으로 적용했다.
- DeepLabv3+, SegFormer-B2, U-Net++, Hybrid Segmentor는 교차 엔트로피와 전경 Dice 손실을 합쳐 학습했다. 512×288 전체 영상 또는 960×540에서 뽑은 512×288 결함 패치를 사용했다. 검증 mIoU로 체크포인트를 정하고 512×288과 960×544에서 좌우 반전까지 포함해 로짓을 평균했다. 배경 로짓 보정값은 검증 mIoU로 선택했다.
- Hybrid Segmentor는 수업의 `model_v2base.py`에 있는 ResNet50과 MiT의 병렬 구조 및 다섯 특징 맵을 사용했다. [MIT 라이선스](HYBRID-LICENSE.txt)를 따르며 패치 전개와 투영은 합성곱으로 구현했다. 검증에서 균열을 놓치는 사례가 많아 특징 추출부를 고정하고 분류층에 클래스 빈도의 역제곱근 가중치를 적용했다. 600스텝 동안 50스텝 간격으로 검증해 50스텝의 파라미터를 채택했다.
- YOLOv8s-Seg는 `../Practical_3/YOLO model/yolov8s-seg.pt`에서 시작해 960 입력으로 학습했다. Ultralytics 검증 fitness로 25에포크 중 17에포크를 선택했다. 겹치는 객체는 높은 신뢰도 순으로 배정하고 클래스별 검증 IoU로 픽셀 임계값을 정했다.
- 연결 영역의 평균 확률 최댓값 또는 YOLO 객체 신뢰도 최댓값에 실습의 최소 면적 기준을 적용했다. 각 결함의 영상 단위 ON/OFF 임계값은 검증 F1으로 정했다. 시험에서는 모델별 가중치의 SHA-256과 정책에 저장한 해시가 일치하는지 확인한다.

## 실행

프로젝트 루트의 PowerShell에서 아래 순서로 실행한다. 학습과 평가를 다시 실행하면 해당 모델의 기존 결과를 갱신한다. 아래 환경은 기존 수업용 CUDA 가상환경을 사용하며 추가 라이브러리는 이 프로젝트 안에서 불러온다.

```powershell
$pythonExe = '../Practical_3/.venv/Scripts/python.exe'
& $pythonExe -m pip install --no-deps --target src/five/.runtime/packages -r src/five/requirements.txt
& $pythonExe src/five/weights.py
& $pythonExe src/five/data.py
& $pythonExe src/five/train_yolo.py
foreach ($modelName in 'deeplab','segformer','unet','hybrid') {
    & $pythonExe src/five/train.py $modelName
}
& $pythonExe src/five/refit.py
& $pythonExe src/five/evaluate.py validate deeplab segformer unet yolo hybrid
& $pythonExe src/five/evaluate.py test deeplab segformer unet yolo hybrid
& $pythonExe src/five/verify.py
```

## 저장 위치

`results/<모델>/`의 `history.csv`는 학습 기록, `policy.json`은 검증 정책, `test.json`은 결함별 시험 지표다. `masks.zip`에 시험 마스크 40장, `test_pixels.csv`에 각 영상의 4×4 혼동행렬, `test_scores.csv`에 존재 판정 점수를 담았다. 검산 시에는 저장 마스크 200장을 정답과 다시 대조한다.

학습된 5개 모델은 로컬 `checkpoints/`의 `deeplab.pt`, `segformer.pt`, `unet.pt`, `yolo.pt`, `hybrid.pt`다. `hybrid_initial.pt`는 분류층 추가 학습 전 보관본이다. 가중치, 원영상 사본, 설치 패키지와 실행 로그는 용량을 고려해 로컬에서 관리한다. GitHub에는 소스와 검증 정책, 가중치 해시, 학습 기록, 시험 마스크와 수치를 보관한다.
