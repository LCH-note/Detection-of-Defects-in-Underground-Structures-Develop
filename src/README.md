# 지하구조물 결함 평가 재현

현재 보고서의 다섯 모델은 [공통 분할 학습 및 시험 절차](five/README.md)에 따라 학습했다. [시험 결과표](five/results/summary.csv)와 학습된 가중치는 각각 `five/results`, `five/checkpoints`에 있다.

## 이전 두 모델의 저장 예측 재평가

보고서는 프로젝트 루트의 `지하구조물_결함평가_실습보고서.docx`에 있다. 실험 코드는 루트에서 실행한다. 모든 시험 점수와 그림은 `src` 아래에 저장한다.

## 입력과 환경

- 배포된 `실행실습/실행실습/` 아래에 원본 `run_practice.py`, `data/unet`, `data/yolo`가 있어야 한다. `각모델 성능 기준치.xlsx`는 프로젝트 루트에 둔다. 원 배포 자료는 수업에서 받은 폴더를 그대로 사용한다.
- 후속 U-Net++ 보정은 이웃 수업 프로젝트 `../Practical_3/data`의 검증 RGB·폴리곤과 시험 RGB를 참조한다. 시험 정답은 최초 실험과 동일한 `data/unet/gt` 40장이다. 검증 식별자와 시험 식별자는 각각 배포 실습과 40/40개 일치한다. 보정 규칙을 재학습할 때만 별도의 `../Practical_3/runs/step3/weights/best.pt`가 필요하다.
- 1차 실험에는 NumPy와 Pillow가 필요하다. 후속 시험 재평가에는 OpenCV가 추가로 필요하며 원래의 `Practical_3/.venv`를 사용했다. 대리 검증을 처음부터 다시 할 때에는 그 환경의 Ultralytics와 PyTorch도 사용한다. 모델 가중치와 원영상은 로컬 수업 자료에서 읽는다.

## 같은 조건에서 점수 확인

```powershell
python src/unet/evaluate.py
python src/unet/evaluate_presence.py validate
python src/unet/evaluate_presence.py test
python src/yolo/evaluate.py validate
python src/yolo/evaluate.py test
& "../Practical_3/.venv/Scripts/python.exe" src/unet/refinement.py test --archive "../Practical_3/data"
python src/검증.py
```

기록된 결과만 검산하려면 마지막 명령으로 충분하다. 기준표의 원 셀을 읽고 40장별 TP·FP·FN 또는 픽셀 혼동행렬을 합쳐 소수점 이하 6자리까지 대조한다.

## 후속 정책의 검증 단계 재현

```powershell
& "../Practical_3/.venv/Scripts/python.exe" src/unet/refinement.py fit --archive "../Practical_3/data"
& "../Practical_3/.venv/Scripts/python.exe" src/unet/rgb/rgb_refinement.py --source "../Practical_3"
```

첫 명령은 검증 폴리곤으로 기하 보정 매개변수를 구한다. 두 번째 명령은 검증 영상에 한해 보관된 YOLO로 대리 마스크를 만들어 RGB 단계의 적용 대상을 결정한다. U-Net++의 최종 시험에는 U-Net++의 기존 마스크·점수와 원영상이 입력된다.

## 근거 파일

- [사전 평가 설계](실험설계.md)와 [후속 평가 설계](unet/후속평가계획.md)
- [U-Net++ 방법·이유·결과](unet/성능개선_방법과_결과.md)와 [단계별 시험 수치](unet/results/refinement_summary.json)
- [YOLO 방법·이유·결과](yolo/성능개선_방법과_결과.md)와 [정책별 시험 수치](yolo/results/test_summary.json)
