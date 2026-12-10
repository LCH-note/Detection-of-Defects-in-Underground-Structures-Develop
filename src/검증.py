"""기준표와 영상별 기록으로 지표 차이를 다시 계산한다. 프로젝트 루트에서 실행한다."""

import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


SRC = Path(__file__).resolve().parent
CLASSES = ("crack", "efflorescence", "spall_detach")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def baselines():
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(SRC.parent / "각모델 성능 기준치.xlsx") as archive:
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        texts = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(item.itertext()) for item in texts.findall("x:si", ns)]
    values = {}
    for cell in sheet.findall(".//x:c", ns):
        value = cell.findtext("x:v", namespaces=ns)
        if value is not None:
            values[cell.attrib["r"]] = strings[int(value)] if cell.get("t") == "s" else float(value)
    assert values["A3"] == "YOLOv8s-Seg" and values["A5"] == "U-Net++"
    return values


def presence_f1(rows, predicted, ground_truth):
    results = []
    for name in CLASSES:
        cases = [r for r in rows if r["class"] == name]
        assert len(cases) == len({row["image"] for row in cases}) == 40
        truth = [int(r[ground_truth]) for r in cases]
        pred = [int(r[predicted]) for r in cases]
        tp = sum(a * b for a, b in zip(truth, pred))
        results.append(2 * tp / (sum(truth) + sum(pred)))
    return sum(results) / len(results)


def pixel_scores(rows):
    assert len(rows) == len({row["image"] for row in rows}) == 40
    matrix = [[sum(int(row[f"gt{i}_pred{j}"]) for row in rows) for j in range(4)] for i in range(4)]
    iou, dice = [], []
    for i in (1, 2, 3):
        tp = matrix[i][i]
        total = sum(matrix[i]) + sum(row[i] for row in matrix)
        iou.append(tp / (total - tp))
        dice.append(2 * tp / total)
    return sum(iou) / 3, sum(dice) / 3


def check(label, value, reported, baseline):
    assert math.isclose(value, reported, abs_tol=1e-12), label
    print(f"{label:28s} {baseline:.3f} -> {value:.6f} ({value - baseline:+.6f})")


def main():
    workbook = baselines()
    yolo, unet = SRC / "yolo/results", SRC / "unet/results"
    policies = json.loads((yolo / "test_summary.json").read_text(encoding="utf-8"))
    rows = read_csv(yolo / "test_cases.csv")
    for policy in ("baseline_f1", policies["primary_policy"]):
        cases = [r for r in rows if r["policy"] == policy]
        check(f"YOLO {policy}", presence_f1(cases, "pred_ON", "GT_ON"),
              policies["macro_f1"][policy], workbook["D3"])
    scores = json.loads((unet / "summary.json").read_text(encoding="utf-8"))
    miou, dice = pixel_scores(read_csv(unet / "per_image_confusion.csv"))
    check("U-Net++ first mIoU", miou, scores["corrected"]["mIoU"], workbook["B5"])
    check("U-Net++ first Dice", dice, scores["corrected"]["Dice"], workbook["C5"])
    presence = json.loads((unet / "presence_summary.json").read_text(encoding="utf-8"))
    check("U-Net++ auxiliary Macro F1",
          presence_f1(read_csv(unet / "presence_test_cases.csv"), "pred", "gt"),
          presence["macro_f1"], workbook["D5"])
    followup = json.loads((unet / "refinement_summary.json").read_text(encoding="utf-8"))
    for stage in ("geometry", "final"):
        miou, dice = pixel_scores(read_csv(unet / f"{stage}_per_image.csv"))
        check(f"U-Net++ {stage} mIoU", miou, followup["stages"][stage]["mIoU"], workbook["B5"])
        check(f"U-Net++ {stage} Dice", dice, followup["stages"][stage]["Dice"], workbook["C5"])


if __name__ == "__main__":
    main()
