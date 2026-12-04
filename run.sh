#!/usr/bin/env bash
# One-command start (Mac/Linux)
set -e
python -m venv venv 2>/dev/null || true
source venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
