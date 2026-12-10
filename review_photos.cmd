@echo off
rem Opens the photo review window for the high-resolution photos (see README).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m photo_review %* || pause
