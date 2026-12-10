@echo off
rem Runs the four evaluation notebooks (see scripts\run_notebooks.py), then writes the comparison.
rem Keep the laptop connected to power and awake. Progress: notebooks\executed\run_log.txt
title Local-LLM-Test: running all notebooks
cd /d "%~dp0"
echo Ollama models:
ollama list
echo.
".venv\Scripts\python.exe" scripts\run_notebooks.py %*
echo.
echo Finished. The log is in notebooks\executed\run_log.txt
echo The comparison is in results\comparison_*.md
pause
