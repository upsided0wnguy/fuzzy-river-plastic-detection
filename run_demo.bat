@echo off
REM Smoke test: synthetic river images, short training, every step of the pipeline.
REM Results go to outputs_demo\ and do not touch the real experiment.
cd /d "%~dp0"
if exist "C:\ML_Workspace\venv\Scripts\activate.bat" call "C:\ML_Workspace\venv\Scripts\activate.bat"
python run_pipeline.py --config config_demo.yaml --demo %*
pause
