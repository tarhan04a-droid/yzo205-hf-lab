"""Download pinned, CPU-friendly model weights to the persistent voice volume."""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

VOX = "https://huggingface.co/ggml-org/VoxCPM2-GGUF/resolve/7ea3060b0878d56dc14325b24daadd18de7a943c"
SENSE = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07"
FILES = {
    "VoxCPM2-Q8_0.gguf": (VOX, 1565764064, "b09cd3afab454f23922632fd474aa0d5d667e128e8bf36e81e77ec7e71fac64b"),
    "mmproj-VoxCPM2-BF16.gguf": (VOX, 2007741504, "2d0be367461d11e12a8544487491936a8f1d61d70d5313bb25dd50a4693be2ee"),
    "model.int8.onnx": (SENSE, 239233841, "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
    "tokens.txt": (SENSE, 315894, None),
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (base, size, checksum) in FILES.items():
        target = directory / filename
        if target.is_file() and target.stat().st_size == size and (not checksum or digest(target) == checksum):
            print(f"Already present: {filename}", flush=True)
            continue
        temporary = target.with_suffix(target.suffix + ".partial")
        print(f"Downloading {filename} ({size / 1e9:.2f} GB)", flush=True)
        with urllib.request.urlopen(f"{base}/{filename}", timeout=120) as response, temporary.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        if temporary.stat().st_size != size or (checksum and digest(temporary) != checksum):
            raise ValueError(f"Size/checksum mismatch: {filename}")
        os.replace(temporary, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("voice-models"))
    download(parser.parse_args().output)
