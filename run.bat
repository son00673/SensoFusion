@echo off
REM One-command start (Windows)
python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
