"""실습 데이터에서 원천 영상 단위로 분리한 공통 실험 목록을 만든다."""
import csv
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ARCHIVE = PROJECT.parent / "Practical_3"
SOURCE = ARCHIVE / "data"
WORK = HERE / "work"
RUNS = HERE / "results"
CLASSES = ("crack", "efflorescence", "spall_detach")


def source_id(stem):
    return re.split(r"_aug|_jpg\.rf\.", stem)[0]


def manifest(split):
    with (HERE / "split.csv").open(encoding="utf-8") as stream:
        return [r["stem"] for r in csv.DictReader(stream) if r["split"] == split]


def prepare():
    names = {s: sorted(p.stem for p in (SOURCE / "images" / s).glob("*.jpg"))
             for s in ("train", "val", "test")}
    holdout = {source_id(n) for s in ("val", "test") for n in names[s]}
    excluded = [n for n in names["train"] if source_id(n) in holdout]
    print("Overlapping training files:", len(excluded))
    # 동일 원본이 증강 횟수에 비례해 과대표집되지 않도록 원본을 한 번씩 사용한다.
    names["train"] = [n for n in names["train"] if n not in excluded and "_aug" not in n
                      and (SOURCE / "images/train" / f"{n}.jpg").stat().st_size > 0]
    ids = [source_id(n) for group in names.values() for n in group]
    assert len(ids) == len(set(ids))
    with (HERE / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "stem", "source_id"))
        for split, stems in names.items():
            print(split, len(stems))
            for stem in stems:
                writer.writerow((split, stem, source_id(stem)))
                for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
                    rel = Path(kind) / split / (stem + ext)
                    (WORK / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(SOURCE / rel, WORK / rel)
    for split, stems in names.items():
        (WORK / f"{split}.txt").write_text(
            "".join(f"./images/{split}/{s}.jpg\n" for s in stems), encoding="utf-8")
    (WORK / "data.yaml").write_text(
        f"path: {WORK.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names: [crack, efflorescence, spall_detach]\n", encoding="utf-8")


if __name__ == "__main__":
    prepare()
