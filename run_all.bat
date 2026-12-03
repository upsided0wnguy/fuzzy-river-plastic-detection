@echo off
REM Full experiment on Windows. Put the dataset path in config.yaml (paths.raw_dataset) first.
REM Resume from a later step with:  run_all.bat --from 3
cd /d "%~dp0"
if exist "C:\ML_Workspace\venv\Scripts\activate.bat" call "C:\ML_Workspace\venv\Scripts\activate.bat"
python run_pipeline.py --config config.yaml %*
pause
