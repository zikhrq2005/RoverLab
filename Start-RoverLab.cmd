@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "VENV=.venv\Scripts\python.exe"
if exist "%VENV%" goto check
echo Preparing a private Python environment for RoverLab...
py -3.12 -c "import sys, struct, tkinter; assert struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv .venv
if errorlevel 1 goto fail
goto check

:fallback
python -c "import sys, struct, tkinter; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto needpython
python -m venv .venv
if errorlevel 1 goto fail

:check
"%VENV%" -c "import tkinter, mujoco, PIL, numpy, glfw; assert mujoco.__version__=='3.4.0'" >nul 2>&1
if not errorlevel 1 goto run
echo Installing 3D dependencies. The first launch needs internet access.
"%VENV%" -m pip install --only-binary=:all: -r requirements-3d.txt
if errorlevel 1 goto fail

:run
"%VENV%" run.py %*
if errorlevel 1 goto fail
popd
exit /b 0

:needpython
echo Install 64-bit Python 3.12 with Tcl/Tk and the Python launcher from https://www.python.org/downloads/windows/
echo Then open Start-RoverLab.cmd again.
goto enderror

:fail
echo RoverLab could not finish. Check the error above.
echo Extract the whole folder to a writable location and check your graphics driver.
:enderror
pause
popd
exit /b 1
