@echo off
setlocal

REM Batch file to run bert_tokenization_updated.py
echo Running Updated BERT Tokenization script...
echo.

REM Change to the script directory
cd /d "%~dp0"

REM Run the Python script
python bert_tokenization_updated.py

REM Pause to see the output (optional, remove if not needed)
echo.
echo Script execution completed.
pause