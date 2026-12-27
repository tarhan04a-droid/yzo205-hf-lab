"""Launch speech recognition/synthesis in short-lived subprocesses on CPU."""
import logging
import math
import os
import re
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable
from pathlib import Path
from functools import lru_cache

from langid.langid import LanguageIdentifier, model

MODEL_DIR = Path(os.environ.get("VOICE_MODEL_DIR", "/voice-models"))
THREADS = int(os.environ.get("VOICE_THREADS", "2"))
MAX_AUDIO_BYTES = 10 * 1024 * 1024
BITIG_MODEL = MODEL_DIR / "ggml/ggml-bitig-large-v1.0-q8_0.bin"
VOICE_REFERENCE = Path(__file__).parent / "ui" / "voice-reference.wav"
WHISPER_SMALL_MODEL = MODEL_DIR / "ggml/ggml-small-q5_1.bin"


def prefetch_voice_weights() -> None:
    """Read speech weights into reclaimable OS page cache at idle I/O priority."""
    weights = [MODEL_DIR / "VoxCPM2-Q8_0.gguf", MODEL_DIR / "mmproj-VoxCPM2-BF16.gguf"]
    started = time.monotonic()
    try:
        subprocess.run(
            ["nice", "-n", "10", "ionice", "-c", "3", "cat", *map(str, weights)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as error:
        logging.getLogger(__name__).warning("Voice page-cache prefetch failed: %s", error)
    else:
        logging.getLogger(__name__).info("Voice page cache prefetched in %.1fs", time.monotonic() - started)


@lru_cache(maxsize=1)
def language_identifier():
    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    identifier.set_languages(["tr", "en"])
    return identifier


def detect_language(text: str, fallback: str = "tr") -> str:
    """Distinguish English and Turkish; numbers inherit the conversation language."""
    tokens = re.findall(r"[^\W\d_]+", text.casefold())
    if not tokens:
        return fallback
    if any(word in {"kimdir", "nedir", "nerede", "nerde", "kaçtır", "kactir", "nedir"} for word in tokens):
        return "tr"
    if tokens[0] in {"hello", "hi", "what", "where", "when", "why", "how", "who", "please", "calculate", "compute", "thanks", "thank", "good", "yes", "no", "tell", "could", "can", "would", "describe", "explain", "the", "is", "are", "do", "does", "did", "give", "which"}:
        return "en"
    if tokens[0] in {"merhaba", "selam", "lütfen", "lutfen", "evet", "hayir", "tamam", "tesekkur", "nedir", "hesapla", "nasil"}:
        return "tr"
    if any(char in text.casefold() for char in "çğıöşü"):
        return "tr"
    language, probability = language_identifier().classify(text)
    return language if probability >= 0.65 else fallback


def transcribe_with_language(audio: bytes) -> tuple[str, str]:
    """Detect the recording language, then use the appropriate local STT model."""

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
            return "", "tr"
        # Whisper's default encoder covers 30 seconds. A short recording needs
        # substantially fewer frames, plus two seconds of silence margin.
        audio_context = min(1500, max(256, math.ceil((duration + 2) * 50)))
        common = ["/opt/whisper/whisper-cli", "-f", str(wav),
                  "-t", str(THREADS), "-ac", str(audio_context), "-ng"]
        detection = subprocess.run(
            [*common, "-m", str(WHISPER_SMALL_MODEL), "-l", "auto", "-dl"],
            check=True, timeout=120, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        log = (detection.stdout + detection.stderr).decode("utf-8", errors="replace")
        match = re.search(r"auto-detected language: ([a-z]+)", log)
        if not match or match.group(1) not in {"tr", "en"}:
            raise ValueError("Yalnızca Türkçe ve İngilizce ses kayıtları destekleniyor.")
        language = match.group(1)
        speech_model = BITIG_MODEL if language == "tr" else WHISPER_SMALL_MODEL
        subprocess.run(
            [*common, "-m", str(speech_model), "-l", language, "-nt", "-otxt",
             "-of", str(output), "-bs", "5"],
            check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        return output.with_suffix(".txt").read_text(encoding="utf-8").strip(), language


def transcribe(audio: bytes) -> str:
    return transcribe_with_language(audio)[0]


EMOTIONS = {
    "Üzgün": "gently sad",
    "Sakin": "calm",
    "Nötr": "neutral",
    "Neşeli": "cheerful",
    "Şakacı": "playful",
    "Heyecanlı": "enthusiastic",
}


def choose_emotion(question: str, answer: str) -> tuple[str, int]:
    """Choose a gentle delivery from the conversation without another model call."""
    query = question.casefold().strip()
    reply = answer.casefold()
    if re.search(r"\b(üzgün|üzüldüm|kaybettim|vefat|yas|başın sağ olsun|sad|grief|lost|sorry for your loss)\b", query + " " + reply):
        return "Üzgün", 1
    if re.search(r"\b(korkuyorum|endişeliyim|panik|yardım edin|afraid|anxious|panic)\b", query):
        return "Sakin", 1
    if re.fullmatch(r"[0-9]{1,2}\s*[+−*/×÷-]\s*[0-9]{1,2}(?:\s*(?:=|kaç|kaçtır|nedir))?[?=.! ]*", query):
        return "Şakacı", 2
    if re.search(r"\b(şaka|espri|komik|fıkra|joke|funny)\b", query):
        return "Şakacı", 2
    if re.search(r"\b(tebrik|başardım|harika|müjde|kazandım|congratulations|great|wonderful|excited)\b", query + " " + reply):
        return "Heyecanlı", 2
    if re.search(r"\b(merhaba|selam|teşekkürler|günaydın|hello|hi|thanks|good morning)\b", query):
        return "Neşeli", 1
    return "Nötr", 2


def synthesize(text: str, emotion: str = "Nötr", intensity: int = 2,
               progress: Callable[[float | None, str], None] | None = None,
               *, language: str = "tr") -> bytes:
    """Run native VoxCPM2 GGUF inference; exiting frees the weights and buffers."""
    if language not in {"tr", "en"}:
        raise ValueError("Yalnızca Türkçe ve İngilizce seslendirme destekleniyor.")
    plain_text = re.sub(r"[`*_#]", "", text).strip()[:3000]
    # An equation already appears in the chat. Speak the result alone for
    # simple arithmetic instead of spending audio frames repeating the question.
    equation = re.fullmatch(r"[0-9+−*/×÷() .-]+=[ \t]*(-?[0-9]+)[.!]?", plain_text)
    if equation:
        plain_text = equation.group(1)
    short_number = len(plain_text) == 1 and plain_text.isascii() and plain_text.isdigit()
    if short_number:
        if language == "en":
            spoken_number = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")[int(plain_text)]
            plain_text = f"Answer: {spoken_number}."
        else:
            spoken_number = ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")[int(plain_text)]
            plain_text = f"Cevap {spoken_number}."
    if not plain_text:
        raise ValueError("Seslendirilecek metin bulunamadı.")
    with tempfile.TemporaryDirectory(prefix="allomaze-tts-") as directory:
        output = Path(directory) / "speech.wav"
        prompt = Path(directory) / "text.txt"
        tone = EMOTIONS.get(emotion, EMOTIONS["Nötr"])
        strength = {1: "subtle", 2: "natural", 3: "expressive"}.get(intensity, "natural")
        # The reference fixes the single speaker identity; the brief prompt
        # changes only delivery. A constant seed reduces stochastic variation.
        delivery = tone if short_number else f"{strength} {tone}"
        prompt.write_text(f"({delivery})" + plain_text, encoding="utf-8")
        # Bound runaway repetition on tiny inputs without cutting normal speech.
        max_frames = (18 if language == "en" else 14) if short_number else min(768, max(20, math.ceil(len(plain_text) * 6.25 / 7) + 20))
        command = ["/opt/llama/llama-tts", "-m", str(MODEL_DIR / "VoxCPM2-Q8_0.gguf"),
             "-mm", str(MODEL_DIR / "mmproj-VoxCPM2-BF16.gguf"), "-f", str(prompt),
             "-t", str(THREADS), "-tb", str(THREADS), "-ngl", "0", "--no-mmproj-offload", "--no-repack",
             "-c", str(min(2048, max(512, len(plain_text) * 2))), "-fa", "on",
             "--tts-speaker-file", str(VOICE_REFERENCE), "--seed", "42", "--temp", "0.85",
             "-n", str(max_frames), "--output", str(output)]
        # The native engine reports generated frames, but the final duration is
        # unknown until decoding ends. The bar is an estimate, capped at 90%.
        expected_frames = max(8, math.ceil(len(plain_text.split()) * 6.25 / 2.5))
        log_path = Path(directory) / "tts.log"
        if progress:
            progress(None, "Ses modeli yükleniyor")
        with log_path.open("wb") as log, log_path.open("r", encoding="utf-8", errors="replace") as reader:
            with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log) as process:
                deadline = time.monotonic() + 900
                reported = 0
                try:
                    while process.poll() is None:
                        if time.monotonic() > deadline:
                            raise subprocess.TimeoutExpired(command, 900)
                        updates = reader.read()
                        frames = re.findall(r"frames generated: (\d+)", updates)
                        if frames and int(frames[-1]) > reported:
                            reported = int(frames[-1])
                            if progress:
                                fraction = min(0.90, 0.1 + 0.8 * reported / expected_frames)
                                progress(fraction, f"Ses üretiliyor · {reported} ses karesi")
                        time.sleep(0.3)
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command, stderr=log_path.read_bytes())
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
        audio = output.read_bytes()
        if progress:
            progress(1.0, "Ses hazır")
        return audio
