"""수업용 원본을 보존하면서 참고 코드의 입력 영상과 마스크를 준비한다."""
import csv
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(PROJECT / "실행실습/실험코드_참고용"), str(HERE.parent / "five")]
import make_semantic_masks as masks
from data import SOURCE, source_id


def prepare_one(image):
    split = image.parent.name
    target = Path("work/images") / split / image.name
    label = SOURCE / "labels" / split / (image.stem + ".txt")
    shutil.copyfile(image, target)
    # OpenCV는 한글 경로를 직접 읽지 못하므로 작업 폴더 기준 상대 경로를 사용한다.
    mask = masks.make_semantic_mask(target, label)
    output = Path("work/semantic_gt") / split / (image.stem + ".png")
    output.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
    return split, image.name, source_id(image.stem), int(mask.max())


def prepare():
    os.chdir(HERE)
    cv2.setNumThreads(1)
    with (Path("work") / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "image", "source_id", "max_class"])
        for split in masks.EXPECTED_COUNTS:
            for folder in ("images", "semantic_gt"):
                (Path("work") / folder / split).mkdir(parents=True, exist_ok=True)
            files = masks.list_images(SOURCE / "images" / split)
            selected = [p for p in files if p.stat().st_size]
            print(split, len(selected), "images, skipped", len(files) - len(selected), flush=True)
            with ThreadPoolExecutor(max_workers=6) as pool:
                writer.writerows(pool.map(prepare_one, selected))
            stream.flush()
    print("Data prepared.", flush=True)


if __name__ == "__main__":
    (HERE / "work").mkdir(exist_ok=True)
    prepare()
