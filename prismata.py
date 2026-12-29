"""Optional local Prismata image jobs. Never forward conversation history."""
import re

import requests
import streamlit as st

API = "http://prismata-backend:8765/api"


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", str(value or "")):
        raise ValueError
    return str(value)


def job_request(path, payload=None):
    response = requests.request("GET" if payload is None else "POST", API + path,
                                json=payload, allow_redirects=False, timeout=(3, 30))
    if response.status_code == 409:
        raise RuntimeError("Prismata başka bir iş yürütüyor.")
    response.raise_for_status()
    return response.json()["job"]


def image_data(asset):
    with requests.get(f"{API}/assets/{identifier(asset['id'])}/file", stream=True,
                      allow_redirects=False, timeout=(3, 30)) as result:
        result.raise_for_status()
        data = bytearray()
        for chunk in result.iter_content(65536):
            data.extend(chunk)
            if len(data) > 12 * 1024 * 1024:
                raise ValueError
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError
    return bytes(data)


def panel():
    state = st.session_state
    with st.expander("Prismata · Görsel üret", icon=":material/image:"):
        st.caption("Yalnızca buraya yazdığın tarif yerel Prismata’ya gider. Tarif ve çıktı Prismata’da saklanır.")
        with st.form("prismata_image"):
            prompt = st.text_area("Görsel tarifi", max_chars=6000)
            submit = st.form_submit_button("Görsel üret", disabled="prismata_job" in state)
        refresh = "prismata_job" in state and st.button("Durumu yenile")
        try:
            if submit and not prompt.strip():
                st.warning("Önce bir görsel tarifi yaz.")
            elif submit:
                job = job_request("/generate/image", {"positive_prompt": prompt.strip(),
                                  "width": 768, "height": 512, "steps": 20, "loras": []})
                state.prismata_job = identifier(job["id"])
                state.pop("prismata_image", None)
                st.rerun()
            if refresh:
                job = job_request("/jobs/" + identifier(state.prismata_job))
                status = job["status"]
                if status == "completed":
                    state.prismata_image = image_data(job["result"]["asset"])
                    del state.prismata_job
                    st.rerun()
                elif status in ("failed", "cancelled"):
                    st.error("Üretim tamamlanmadı. Prismata geçmişini kontrol et.")
                else:
                    st.info("Üretim sürüyor.")
            if "prismata_job" in state:
                st.caption("İş · " + state.prismata_job[:10])
                if st.button("Takibi bırak", help="Prismata’daki işi iptal etmez."):
                    del state.prismata_job
                    st.rerun()
            if "prismata_image" in state:
                st.image(state.prismata_image, width="stretch")
                st.download_button("PNG indir", state.prismata_image, "prismata.png", "image/png")
        except RuntimeError as error:
            st.warning(str(error))
        except (requests.RequestException, ValueError, TypeError, KeyError):
            st.warning("Prismata sonucu alınamadı. Yeniden göndermeden önce Prismata’daki işleri kontrol et.")
