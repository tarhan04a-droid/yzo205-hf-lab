"""Public Streamlit entry point. Inference stays on the Allomaze EC2 host."""
import streamlit as st

st.set_page_config(page_title="Allomaze · Bilge", layout="wide", initial_sidebar_state="collapsed")
# Update the HTTPS origin after EC2 stop/start if the public IP changes.
origin = "https://13.60.174.166"
st.html("""
<style>
[data-testid="stMainBlockContainer"] {padding:0;max-width:none}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:0}
[data-testid="stHeader"] {display:none}
[data-testid="stMainBlockContainer"] iframe {
    display:block; width:100%; height:calc(100dvh - 38px); border:0;
}
.direct {display:flex;align-items:center;justify-content:space-between;height:38px;
    padding:0 16px;background:#f5f2ef;color:#141516;font:13px system-ui}
.direct a {color:#98000d;font-weight:600}
</style>
""")
st.html(f'<div class="direct"><strong>Allomaze · Bilge</strong>'
        f'<a href="{origin}/" target="_blank" rel="noopener noreferrer">Tam ekranda aç ↗</a></div>')
st.iframe(origin + "/?embed=true", height=700)
