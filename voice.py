"""Launch speech recognition/synthesis in short-lived subprocesses on CPU."""
import math
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

MODEL_DIR = Path(os.environ.get("VOICE_MODEL_DIR", "/voice-models"))
THREADS = int(os.environ.get("VOICE_THREADS", "2"))
MAX_AUDIO_BYTES = 10 * 1024 * 1024
BITIG_MODEL = MODEL_DIR / "ggml/ggml-bitig-large-v1.0-q8_0.bin"


def transcribe(audio: bytes) -> str:
    """Decode Turkish with Bitig Q8 in a fresh native process."""
    if not audio or len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("En fazla 10 MB boyutunda bir ses dosyası seç.")
    with tempfile.TemporaryDirectory(prefix="allomaze-stt-") as directory:
        recording = Path(directory) / "recording"
        wav = Path(directory) / "speech.wav"
        output = Path(directory) / "transcript"
        recording.write_bytes(audio)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(recording),
             "-t", "120", "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
            check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        with wave.open(str(wav), "rb") as converted:
            duration = converted.getnframes() / converted.getframerate()
        if duration < 0.1:
            return ""
        # Whisper's default encoder covers 30 seconds. A short recording needs
        # substantially fewer frames, plus two seconds of silence margin.
        audio_context = min(1500, max(256, math.ceil((duration + 2) * 50)))
        subprocess.run(
            ["/opt/whisper/whisper-cli", "-m", str(BITIG_MODEL), "-f", str(wav),
             "-l", "tr", "-t", str(THREADS), "-nt", "-otxt", "-of", str(output),
             "-bs", "5", "-ac", str(audio_context), "-ng"],
            check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        return output.with_suffix(".txt").read_text(encoding="utf-8").strip()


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
             "-t", str(THREADS), "-tb", str(THREADS), "-ngl", "0", "--no-mmproj-offload",
             "-c", str(min(2048, max(512, len(plain_text) * 2))), "-fa", "on",
             "-n", "768", "--output", str(output)],
            check=True, timeout=900, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        return output.read_bytes()
