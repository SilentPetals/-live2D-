@echo off
set "LAUNCHER=%~dp0live2d_hakimi\launch_studio.py"
where pythonw >nul 2>&1
if %errorlevel%==0 (
  start "" pythonw "%LAUNCHER%" %*
) else (
  start "" pyw "%LAUNCHER%" %*
)
