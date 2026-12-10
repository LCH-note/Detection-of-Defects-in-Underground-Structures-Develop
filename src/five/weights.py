"""모델 초기화에 쓰는 공개 가중치를 크기와 SHA-256으로 확인하고 보관한다."""
from hashlib import file_digest

import requests

from data import HERE

SEGFORMER = "https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve/main/"
SOURCES = {
    "resnet34.pth": ("https://download.pytorch.org/models/resnet34-b627a593.pth",
                     "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"),
    "resnet50.pth": ("https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
                     "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"),
    "config.json": (SEGFORMER + "config.json",
                    "ee7400840fdb1e5045f0b2eba78bf053df8e33a309c4acec31705a48c8cc5c00"),
    "pytorch_model.bin": (SEGFORMER + "pytorch_model.bin",
                          "187ca07bea003a5717c63d04ea90b07f33cd033c0ebf44b4b89fce5070d6c8f3"),
}


if __name__ == "__main__":
    directory = HERE / ".runtime/weights"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        target = directory / name
        path = target if target.exists() else target.with_suffix(".download")
        if path != target:
            with requests.get(url, stream=True, timeout=90) as response, path.open("wb") as stream:
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == expected, name
        if path != target:
            path.replace(target)
        print(name, target.stat().st_size)
