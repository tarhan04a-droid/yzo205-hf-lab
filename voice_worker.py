"""One-shot speech recognition process. Its model is released when the process exits."""
import argparse
import os
from pathlib import Path

MODEL_DIR = Path(os.environ.get("VOICE_MODEL_DIR", "/voice-models"))
THREADS = int(os.environ.get("VOICE_THREADS", "2"))


def transcribe(path: Path, language: str) -> str:
    if language == "tr":
        # SenseVoiceSmall does not have a Turkish checkpoint. Keep Turkish STT offline.
        from faster_whisper import WhisperModel

        model = WhisperModel("/opt/whisper-base", device="cpu", compute_type="int8", cpu_threads=THREADS)
        segments, _ = model.transcribe(str(path), language="tr", beam_size=1,
                                      condition_on_previous_text=False, clip_timestamps="0,120")
        return " ".join(segment.text.strip() for segment in segments).strip()

    import numpy as np
    import sherpa_onnx
    from faster_whisper.audio import decode_audio

    # Decode formats accepted by the existing uploader and normalize to mono 16 kHz.
    samples = decode_audio(str(path), sampling_rate=16000)[:120 * 16000]
    if not samples.size or np.max(np.abs(samples)) < 0.0001:
        return ""
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(MODEL_DIR / "model.int8.onnx"), tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=THREADS, sample_rate=16000, language=language, use_itn=True,
        provider="cpu",
    )
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--language", choices=["tr", "auto", "en", "zh", "yue", "ja", "ko"], default="tr")
    args = parser.parse_args()
    # Only the transcript goes to stdout; diagnostics remain on stderr.
    print(transcribe(args.path, args.language))
