@echo off
REM Offline backup: runs the app on this laptop, no internet needed.
cd /d "%~dp0"
echo Starting the Team 27 app at http://localhost:8501 ...
echo Keep this window open during the demo. Close it to stop the app.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
python -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
pause
