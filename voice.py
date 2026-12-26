"""Launch speech recognition/synthesis in short-lived subprocesses on CPU."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL_DIR = Path(os.environ.get("VOICE_MODEL_DIR", "/voice-models"))
THREADS = int(os.environ.get("VOICE_THREADS", "2"))
MAX_AUDIO_BYTES = 10 * 1024 * 1024
WORKER = Path(__file__).with_name("voice_worker.py")


def transcribe(audio: bytes, language: str) -> str:
    if not audio or len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("En fazla 10 MB boyutunda bir ses dosyası seç.")
    with tempfile.TemporaryDirectory(prefix="allomaze-stt-") as directory:
        path = Path(directory) / "recording"
        path.write_bytes(audio)
        result = subprocess.run(
            [sys.executable, str(WORKER), str(path), "--language", language],
            capture_output=True, text=True, check=True, timeout=180,
        )
        return result.stdout.strip()


def synthesize(text: str) -> bytes:
    """Run native VoxCPM2 GGUF inference; exiting frees the weights and buffers."""
    plain_text = re.sub(r"[`*_#]", "", text).strip()[:3000]
    if not plain_text:
        raise ValueError("Seslendirilecek metin bulunamadı.")
    with tempfile.TemporaryDirectory(prefix="allomaze-tts-") as directory:
        output = Path(directory) / "speech.wav"
        prompt = Path(directory) / "text.txt"
        prompt.write_text("(A calm, clear narrator)" + plain_text, encoding="utf-8")
        subprocess.run(
            ["/opt/llama/llama-tts", "-m", str(MODEL_DIR / "VoxCPM2-Q8_0.gguf"),
             "-mm", str(MODEL_DIR / "mmproj-VoxCPM2-BF16.gguf"), "-f", str(prompt),
             "-t", str(THREADS), "-ngl", "0", "--no-mmproj-offload", "-c", "2048",
             "-n", "768", "--output", str(output)],
            check=True, timeout=900, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        return output.read_bytes()
