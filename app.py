import io
import json
import os
import re
import subprocess
from collections.abc import Iterator

import requests
import streamlit as st
from faster_whisper import WhisperModel

MODEL_ENDPOINT = os.environ.get("MODEL_ENDPOINT", "http://model:8080").rstrip("/")
MODEL_NAME = os.environ.get("MODEL_NAME", "allomaze")
SYSTEM_PROMPT = (
    "Sen Allomaze adlı Türkçe konuşan yardımcı sohbet asistanısın. "
    "Soruyu doğrudan, anlaşılır ve kısa biçimde cevapla. "
    "Bilmediğin veya doğrulayamadığın bilgiyi uydurma; belirsizliğini açıkça belirt. "
    "Sorunun bağlamından sapma ve aynı düşünceyi tekrarlama. "
    "Kullanıcı başka dilde sorarsa o dilde yanıtla."
)
MAX_INPUT_CHARS = int(os.environ.get("CHAT_INPUT_CHARS", "1200"))
MAX_HISTORY_CHARS = int(os.environ.get("CHAT_HISTORY_CHARS", "5000"))
MODEL_CONTEXT = int(os.environ.get("LLAMA_CONTEXT", "4096"))
PROMPT_TOKEN_BUDGET = min(
    int(os.environ.get("CHAT_PROMPT_TOKENS", "1000")),
    MODEL_CONTEXT - int(os.environ.get("MODEL_MAX_TOKENS", "192")) - 64,
)
MAX_OUTPUT_TOKENS = int(os.environ.get("MODEL_MAX_TOKENS", "192"))
WHISPER_THREADS = int(os.environ.get("WHISPER_THREADS", "4"))
MAX_AUDIO_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="Allomaze | YZO 205", page_icon="✦", layout="centered")
st.title("Allomaze")
st.caption("YZO 205 · Kıvılcım-Bilge-9B-Instruct-TR · Q4_K_M")
st.markdown("[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license). Bağımsız öğrenci projesi.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "voice_text" not in st.session_state:
    st.session_state.voice_text = ""


def prompt_token_count(messages: list[dict[str, str]]) -> int:
    template = requests.post(
        f"{MODEL_ENDPOINT}/apply-template", json={"messages": messages}, timeout=(10, 30)
    )
    template.raise_for_status()
    tokens = requests.post(
        f"{MODEL_ENDPOINT}/tokenize",
        json={"content": template.json()["prompt"], "add_special": True, "parse_special": True},
        timeout=(10, 30),
    )
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


def compact_context(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    # Keep the original question and system prompt intact. Remove whole older
    # turns rather than using the small model to generate potentially false summaries.
    system = {"role": "system", "content": SYSTEM_PROMPT}
    history = [messages[-1]]
    if prompt_token_count([system, *history]) > PROMPT_TOKEN_BUDGET:
        raise RuntimeError("Soru bağlam sınırını aşıyor. Daha kısa bir soru yaz.")
    total_chars = len(messages[-1]["content"])
    for offset in range(len(messages) - 3, -1, -2):
        turn = messages[offset:offset + 2]
        turn_chars = sum(len(item["content"]) for item in turn)
        if total_chars + turn_chars > MAX_HISTORY_CHARS:
            break
        candidate = [*turn, *history]
        if prompt_token_count([system, *candidate]) > PROMPT_TOKEN_BUDGET:
            break
        history = candidate
        total_chars += turn_chars
    return [system, *history]


def stream_reply(messages: list[dict[str, str]]) -> Iterator[str]:
    payload = {
        "model": MODEL_NAME,
        "messages": compact_context(messages),
        "temperature": 0.25,
        "top_p": 0.85,
        "dry_multiplier": 0.4,
        "repeat_penalty": 1.0,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": True,
    }
    with requests.post(
        f"{MODEL_ENDPOINT}/v1/chat/completions", json=payload, stream=True, timeout=(10, 180)
    ) as response:
        if response.status_code == 503:
            raise RuntimeError("Model yükleniyor. Biraz bekleyip tekrar dene.")
        response.raise_for_status()
        response.encoding = "utf-8"
        completed = False
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                completed = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError("Model isteği tamamlayamadı.")
            choices = chunk.get("choices", [])
            if not choices:
                continue
            content = choices[0].get("delta", {}).get("content")
            if content:
                yield content
            if choices[0].get("finish_reason") is not None:
                completed = True
        if not completed:
            raise RuntimeError("Yanıt bağlantısı tamamlanmadan kapandı.")


@st.cache_resource(show_spinner=False)
def load_whisper() -> WhisperModel:
    return WhisperModel("/opt/whisper-base", device="cpu", compute_type="int8", cpu_threads=WHISPER_THREADS)


def transcribe(audio: bytes) -> str:
    if not audio or len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("En fazla 10 MB boyutunda bir ses dosyası seç.")
    segments, _ = load_whisper().transcribe(
        io.BytesIO(audio), language="tr", beam_size=1, vad_filter=True,
        condition_on_previous_text=False, clip_timestamps="0,120"
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def synthesize(text: str) -> bytes:
    # Plain text avoids reading Markdown formatting aloud. No shell is involved.
    plain_text = re.sub(r"[`*_#]", "", text)[:3000]
    result = subprocess.run(
        ["espeak-ng", "-v", "tr", "-s", "155", "--stdin", "--stdout"],
        input=plain_text.encode("utf-8"), capture_output=True, check=True, timeout=20,
    )
    return result.stdout


def render_answer(index: int, text: str) -> None:
    st.markdown(text)
    play_now = st.button("Yanıtı sesli oku", key=f"speak_{index}")
    if play_now:
        try:
            st.session_state.speech = (index, synthesize(text))
        except (OSError, subprocess.SubprocessError):
            st.error("Sesli yanıt üretilemedi.")
    speech = st.session_state.get("speech")
    if speech and speech[0] == index:
        st.audio(speech[1], format="audio/wav", autoplay=play_now)


voice_question = None
with st.sidebar:
    st.header("Sohbet")
    if st.button("Yeni sohbet", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("speech", None)
        st.session_state.voice_text = ""
        st.rerun()
    st.divider()
    st.subheader("Sesli soru")
    st.caption("Mikrofon HTTPS veya localhost gerektirebilir. HTTP adresinde ses dosyası yükleyebilirsin.")
    recording = st.audio_input("Sesini kaydet", sample_rate=16000)
    uploaded = st.file_uploader("Ses dosyası yükle", type=["wav", "mp3", "m4a", "ogg", "flac"])
    audio = uploaded if uploaded is not None else recording
    if st.button("Sesi yazıya çevir", disabled=audio is None, use_container_width=True):
        with st.spinner("Ses çözümleniyor…"):
            try:
                transcription = transcribe(audio.getvalue())[:MAX_INPUT_CHARS]
                st.session_state.voice_text = transcription
                if not transcription:
                    st.warning("Anlaşılır konuşma bulunamadı. Tekrar deneyebilirsin.")
            except Exception:
                st.error("Ses dosyası çözümlenemedi. Daha kısa veya farklı bir dosya dene.")
    st.text_area("Algılanan soru", key="voice_text", max_chars=MAX_INPUT_CHARS, height=100)
    if st.button("Sesli soruyu gönder", disabled=not st.session_state.voice_text.strip(), use_container_width=True):
        voice_question = st.session_state.voice_text.strip()
    st.caption("Ses tanıma: yerel Whisper · Sesli cevap: yerel eSpeak NG")
    st.caption("Bağlam sıkıştırma etkin · Son soru korunur, eski turlar token sınırına göre çıkarılır.")

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(index, message["content"])
        else:
            st.markdown(message["content"])

text_question = st.chat_input("Allomaze'e bir soru sor…", max_chars=MAX_INPUT_CHARS)
question = (text_question or voice_question or "").strip()
if question:
    user_message = {"role": "user", "content": question}
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_reply([*st.session_state.messages, user_message]))
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Model boş bir yanıt gönderdi. Tekrar dene.")
        except (requests.RequestException, ValueError, RuntimeError) as error:
            st.error(f"Yanıt alınamadı: {error}")
        else:
            st.session_state.messages.extend([user_message, {"role": "assistant", "content": answer}])
            st.rerun()
