"""Streamlit Community Cloud entry point.

A password screen comes first. Set APP_PASSWORD in the app's secrets; without it the default password below applies.
Sign-in accounts and the local Ollama model are off on the hosted demo.
"""
import hmac
import os
import runpy
from pathlib import Path

import streamlit as st

os.environ.setdefault("ACCOUNTS", "off")
os.environ.setdefault("OLLAMA", "off")


DEFAULT_PASSWORD = "123456"  # used only when APP_PASSWORD is not set in the app secrets


def _password():
    try:
        return os.environ.get("APP_PASSWORD") or st.secrets.get("APP_PASSWORD") or DEFAULT_PASSWORD
    except Exception:
        return os.environ.get("APP_PASSWORD") or DEFAULT_PASSWORD


def _gate():
    pw = _password()
    if not pw:
        st.error("This demo is closed: APP_PASSWORD is not set in the app secrets.")
        st.stop()
    if st.session_state.get("_gate_ok"):
        return
    st.markdown("### Rxplain (research demo)")
    with st.form("gate"):
        given = st.text_input("Password", type="password")
        if st.form_submit_button("Open"):
            if hmac.compare_digest(given.encode(), str(pw).encode()):
                st.session_state["_gate_ok"] = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()


_gate()
runpy.run_path(str(Path(__file__).resolve().parent / "code" / "app.py"), run_name="__main__")
