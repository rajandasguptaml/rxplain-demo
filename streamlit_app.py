"""Streamlit Community Cloud entry point. Sign-in and the local Ollama model are off on the hosted demo."""
import os
import runpy
from pathlib import Path

os.environ.setdefault("ACCOUNTS", "off")
os.environ.setdefault("OLLAMA", "off")
runpy.run_path(str(Path(__file__).resolve().parent / "code" / "app.py"), run_name="__main__")
