# 참고 코드로 다섯 모델 재학습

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
