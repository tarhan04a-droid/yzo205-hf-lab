"""Download pinned, CPU-friendly model weights to the persistent voice volume."""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

VOX = "https://huggingface.co/ggml-org/VoxCPM2-GGUF/resolve/7ea3060b0878d56dc14325b24daadd18de7a943c"
BITIG = "https://huggingface.co/turkish-sa-asr/bitig-large-v1.0/resolve/6c33b0f0d82c4822eaf6ec9258ef37c494d85ec3"
WHISPER = "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1"
FILES = {
    "ggml/ggml-small-q5_1.bin": (WHISPER, 190085487, "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"),
    "VoxCPM2-Q8_0.gguf": (VOX, 1565764064, "b09cd3afab454f23922632fd474aa0d5d667e128e8bf36e81e77ec7e71fac64b"),
    "mmproj-VoxCPM2-BF16.gguf": (VOX, 2007741504, "2d0be367461d11e12a8544487491936a8f1d61d70d5313bb25dd50a4693be2ee"),
    "ggml/ggml-bitig-large-v1.0-q8_0.bin": (BITIG, 1656538283, "39da62fd3530095306696790571b999886d35da194ab567d0a1fd6abe2051713"),
    "LICENSE": (BITIG, 11358, None),
    "NOTICE": (BITIG, 595, None),
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (base, size, checksum) in FILES.items():
        target = directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == size and (not checksum or digest(target) == checksum):
            print(f"Already present: {filename}", flush=True)
            continue
        temporary = target.with_suffix(target.suffix + ".partial")
        print(f"Downloading {filename} ({size / 1e9:.2f} GB)", flush=True)
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset != size:
            # Resume interrupted transfers; if the server ignores Range, restart safely.
            remote_filename = Path(filename).name if base == WHISPER else filename
            request = urllib.request.Request(f"{base}/{remote_filename}", headers={"Range": f"bytes={offset}-"} if 0 < offset < size else {})
            with urllib.request.urlopen(request, timeout=120) as response:
                append = offset > 0 and response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                with temporary.open("ab" if append else "wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
        if temporary.stat().st_size != size or (checksum and digest(temporary) != checksum):
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Size/checksum mismatch: {filename}")
        os.replace(temporary, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("voice-models"))
    download(parser.parse_args().output)
