@echo off
cd /d "%~dp0"
if not exist .venv (python -m venv .venv)
call .venv\Scripts\activate
python -m pip install -r requirements.txt || goto :error
python -m streamlit run app/streamlit_app.py
goto :eof
:error
echo Installation failed. Check that Python 3.12 or 3.13 is installed.
pause
