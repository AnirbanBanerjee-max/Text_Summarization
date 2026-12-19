@echo off
cd /d "%~dp0"
echo Starting AI Content Summarizer Studio Dashboard...
echo Open http://localhost:8080 in your browser!
start "" "http://localhost:8080"
".venv\Scripts\python.exe" app.py
pause
