# 참고 코드로 다섯 모델 재학습

## 모델별 원인 검증 실험

프로젝트 루트의 VS Code PowerShell에서 실행한다. `plan`은 실행 순서를 표시하고, `inference`는 기존 U-Net++와 YOLO의 640 학습 가중치를 각각 640과 960으로만 평가한다. `run`은 같은 해상도 평가를 먼저 확인한 뒤 아래 순서대로 재학습한다. 중단하면 같은 명령을 다시 실행한다.

```powershell
$pythonExe = '../Practical_3/.venv/Scripts/python.exe'
& $pythonExe -B -u src/reference_suite/priority.py inference
& $pythonExe -B -u src/reference_suite/priority.py run
```

| 순서 | 변경 조건 | 비교 방법 |
|---|---|---|
| 1 | DeepLabv3+의 교차 엔트로피 균열 가중치 1 → 1.5 | 다른 클래스 가중치 1, 전경 Dice 계수 0.5. 균열 픽셀 재현율·IoU와 영상 FP를 비교한다. |
| 2 | U-Net++ 학습 영상의 50% 확률로 결함 중심 패치 사용 | 결함 픽셀을 골라 원영상 가로·세로 절반 크기로 영상과 마스크를 함께 자른 뒤 기존 640 레터박스를 적용한다. 검증과 시험은 전체 영상이다. |
| 3 | YOLO 학습 해상도 640 → 960 | 배치 4, 체크포인트 선택용 검증 640. 960 학습 가중치를 640과 960에서 각각 평가해 기존 가중치와 같은 추론 크기에서 비교한다. |
| 4 | SegFormer-B2의 사전 증강본을 원천별 대표 파일 하나로 대체 | 3,918개 위치와 셔플 시드는 유지한다. 원본 파일을 우선하고 없으면 같은 원천에서 대표 파일을 고른다. 기존 실행의 실제 종료 에포크까지 같은 스케줄로 학습하고 전체 구간 최고 검증 가중치와 기존 최고 에포크에 맞춘 가중치(`p4-matched`)를 각각 평가한다. 대응표는 `training_slots.csv`에 저장한다. |
| 5 | DeepLabv3+의 전경 Dice 계수 0.5 → 1.0 | 모든 클래스의 교차 엔트로피 가중치는 1이다. |
| 6 | SegFormer-B2의 누적 갱신 횟수 | 같은 학습 경로에서 실제 옵티마이저 갱신 552·3,918·7,836·19,590회에 가중치와 검증 결함별 IoU를 저장한다. 552는 기존 133장·배치 6·24에포크의 명목 갱신 수다. 최종 시험은 검증 최고 가중치로 평가한다. |

각 재학습은 3,918장 baseline의 사전학습 초기화에서 독립적으로 시작한다. 에포크 한도 30, 워커 4, 모델별 배치는 baseline과 같다. 임계값은 각 조건의 검증 40장에서 같은 규칙으로 선택하고 시험 40장에 적용한다. 평가 전용 실행에는 사용한 가중치 파일의 SHA-256을 기록한다.

결과는 `src/reference_suite/runs/priority-*/`에 저장된다. `priority-comparison.csv`에는 완료된 조건별 검증 영상 Macro F1, 시험 mIoU·Dice·Macro F1, 결함별 픽셀 정밀도·재현율·IoU와 영상 TP·FP·FN이 들어간다. `delta_baseline_*`는 기존 640 baseline 대비, `delta_control_*`는 행의 `control` 대비 차이다. YOLO의 학습 해상도 효과는 두 모델의 추론 크기를 같게 맞춘 행에서 읽는다. `priority-validation-steps.csv`에는 6번 실험의 검증 곡선을 저장한다. 두 CSV는 각 실행 완료 후 갱신되며 `priority.py compare`로 다시 만들 수 있다.

## 중복 제거 학습과 개선 방법 비교

VS Code의 PowerShell 터미널을 프로젝트 루트에서 연다. 아래 첫 명령은 준비된 수업용 데이터에서 시험 영상과 원천 ID가 같은 학습 파일 55개를 빼고, 별도 폴더 `src/segformer_reference/work-3918`에 복사한다. 검증과 시험은 각각 기존 40장을 유지한다. 준비된 3,973장 폴더가 없다면 문서 끝의 데이터 준비 명령을 먼저 실행한다.

```powershell
$pythonExe = '../Practical_3/.venv/Scripts/python.exe'
& $pythonExe -B -u src/reference_suite/ablation.py check --variant baseline
& $pythonExe -B -u src/reference_suite/ablation.py run
```

모든 실험에 학습 영상 3,918장, 입력 640×640, 최대 30에포크, 학습 워커 4, 조기 종료 기준 8에포크를 적용한다. 배치는 DeepLabv3+ 1, SegFormer-B2 1, U-Net++ 2, YOLOv8s-Seg 4, Hybrid Segmentor 1이다. DeepLabv3+는 배치 1로 학습할 수 있도록 ASPP 전역 풀링 뒤의 BatchNorm에 저장된 통계를 사용한다.

| 실행 이름 | 의미 분할 모델 네 종 | YOLOv8s-Seg |
|---|---|---|
| `baseline` | 참고 코드의 증강과 손실 유지 | 참고 코드의 증강과 손실 유지 |
| `augment` | 학습 영상에만 무작위 감마 보정 추가(0.7~1.5) | 밝기 증강 `hsv_v` 0.25 → 0.40 |
| `loss` | 전경 Dice 손실 가중치 0.5 → 1.0 | 분류 손실 가중치 `cls` 0.50 → 0.75 |

각 실험은 같은 초기 가중치에서 시작한다. 한 명령이 실험 3종과 모델 5종을 순차 실행한다. 중단 뒤 같은 명령을 실행하면 시험 완료 모델을 건너뛰고 마지막 체크포인트부터 진행한다. 일부만 실행하려면 `run --variant augment --model yolo`처럼 지정한다.

완료된 15건의 mIoU, Dice, ON/OFF Macro F1은 `src/reference_suite/runs/dedup-640-comparison.csv`에 모인다. 개별 실행을 마친 뒤에는 `ablation.py compare`로도 만들 수 있다. `delta_course_*`는 수업 기준치와의 차이이고, `delta_baseline_*`는 동일한 3,918장 조건 안의 기준 실험과의 차이다. 원천 중복 제거와 해상도 등의 조건이 수업 기준치와 다르므로 증강이나 손실 변경의 효과는 `delta_baseline_*`로 읽는다. 결과는 단일 시드의 비교다.

## 기존 3,973장 참고 실행

현재 PC에서 VS Code로 프로젝트 루트를 열고 PowerShell 터미널을 사용한다.

```powershell
$pythonExe = '../Practical_3/.venv/Scripts/python.exe'
& $pythonExe -B -u src/reference_suite/run.py check
& $pythonExe -B -u src/reference_suite/run.py run
```

`check`는 데이터 수량, CUDA, 모델·사전 학습 가중치 로딩과 Windows 데이터 로더를 확인한다. 모델의 학습과 시험은 `run`에서 실행한다. 실행 순서는 **DeepLabv3+ → SegFormer-B2 → U-Net++ → YOLOv8s-Seg → Hybrid Segmentor**다. 기본 학습 배치는 2, 워커는 4다.

| 모델 | 참고 학습 코드 | 유지한 주요 설정 |
|---|---|---|
| DeepLabv3+ | `comparison_experiment.py` | ImageNet ResNet50, AdamW 0.00015, 교차 엔트로피 + 0.5 × 전경 Dice 손실 |
| SegFormer-B2 | `comparison_experiment.py` | NVIDIA ADE20K 초기화, AdamW 0.00006, 교차 엔트로피 + 0.5 × 전경 Dice 손실 |
| U-Net++ | `06_unetplusplus_960.py` | ImageNet ResNet34, AdamW 0.00015, 그래디언트 누적 2배치 |
| YOLOv8s-Seg | `01_yolo_960.py` | COCO 가중치, AdamW 0.0003, 코사인 스케줄, 참고 코드의 증강과 시험 절차 |
| Hybrid Segmentor | `04_hybrid_segmentor_960.py` | ResNet50 + MiT, 학습률 0.00005, FP32, 그래디언트 누적 4배치, 검증 mIoU 기반 스케줄 |

공통 입력 크기 기본값은 `run.py`의 `DEFAULT_IMG_SIZE = 960`이다. `--img-size`에 32 이상의 32의 배수를 지정하면 다섯 모델이 해당 정사각형 입력 크기를 학습과 시험에 사용한다. 예를 들어 640×640 실험은 별도 폴더에서 실행한다.

```powershell
& $pythonExe -B -u src/reference_suite/run.py run --img-size 640 --run reference-640
```

최대 학습 에포크의 기본값은 30이며 `--epochs`로 바꿀 수 있다. 예를 들어 `run --epochs 20 --run reference-20`은 최대 20에포크 실험을 시작한다. 재개할 때는 처음과 같은 에포크 값과 실행 이름을 지정한다. 조기 종료 기준은 8에포크다. Hybrid는 같은 파라미터와 계산식을 사용하면서 미사용 attention 가중치를 생략하고 역전파용 활성값 일부를 다시 계산한다. 실행 환경과 연산 경로가 달라 원 서버와 비트 단위로 일치하는 결과를 보장할 수 없다.

## 중단과 재개

체크포인트가 기록된 뒤 터미널에서 Ctrl+C로 중단한다. 같은 폴더에서 같은 `run` 명령을 실행하면 시험까지 끝난 모델은 건너뛰고, 미완료 모델은 마지막 완료 에포크 다음부터 진행한다. 첫 체크포인트 전에 중단하면 해당 모델의 첫 에포크부터 시작한다. 시험이 중단돼도 학습이 완료된 모델의 최적 가중치를 재사용한다.

- 모델별 `last.pt`에 모델과 옵티마이저 상태를 저장한다. YOLO는 `train/comparison/weights/last.pt`에서 Ultralytics의 기본 재개 상태를 읽는다.
- 시험에는 검증에서 선정한 `best.pt`를 사용한다. 중단 시 진행 중인 에포크의 배치와 워커 난수 상태는 저장하지 않는다.
- 모델 하나만 실행할 때는 `run --model unet`처럼 지정한다. 모델 이름은 `deeplab`, `segformer`, `unet`, `yolo`, `hybrid`다.
- 해상도나 배치를 변경할 때는 별도 실행 이름을 사용한다. 예를 들어 `run --model hybrid --batch 1 --run hybrid-batch1`은 새 실험을 만든다. 이전 실행을 재개할 때는 해상도, 배치, 워커를 그대로 둔다.

최종 `[ALL DONE]`이 표시되면 `src/reference_suite/runs/reference-3973/summary.json`에 모델별 mIoU, Dice, ON/OFF Macro F1이 저장된다. 각 모델 폴더에 학습 기록, 최적 가중치, 결함별 시험 지표와 검증에서 결정한 ON/OFF 임계값이 저장된다.

## 데이터와 환경

준비된 공통 데이터는 `src/segformer_reference/work`에 있다. 빈 JPG 63개를 제외한 학습 3,973장, 검증 40장, 시험 40장을 사용한다. 참고 코드에서 마지막 불완전 배치를 버리는 학습 루프는 해당 동작을 유지하므로, 배치 2에서는 한 에포크마다 섞인 학습 목록에서 1장이 그 에포크의 마지막 배치에서 제외된다.

시험 영상 1장과 원천 ID가 같은 학습 파일 55개를 참고 학습 수량에 맞춰 포함했다. 이 중복은 실행별 결과에 기록한다. 원 서버의 전체 파일 목록은 제공되지 않았다. 이 실행은 기존 133장 실험과 폴더를 분리한다.

현재 PC에는 수업 가상환경, 기존 `src/five/.runtime` 패키지, Hybrid의 Lightning 관련 패키지와 각 모델의 사전 학습 가중치가 준비돼 있다. 공통 데이터 폴더를 복구해야 하는 경우에만 다음을 실행한다.

```powershell
& $pythonExe -B -u src/segformer_reference/prepare.py
& $pythonExe -B -u src/reference_suite/prepare_yolo.py
```
