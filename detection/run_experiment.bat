@echo off
rem Run inside the extracted package with an activated Python environment.
rem Pass all options directly, e.g. run_experiment.bat --model sd2 --num-noises 4
python "%~dp0run.py" %*
exit /b %errorlevel%
