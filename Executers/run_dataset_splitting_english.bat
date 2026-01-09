@echo off
setlocal

REM Batch file to run dataset_splitting_english.py
echo Running Dataset Splitting (English) script...
echo.

REM Change to the script directory
cd /d "%~dp0"

REM Run the Python script
python dataset_splitting_english.py

REM Pause to see the output (optional, remove if not needed)
echo.
echo Script execution completed.
pause