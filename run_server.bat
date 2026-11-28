@echo off
rem BeamNG.Earth: start the world server with the recommended options.
rem Double-click this file, then start BeamNG.drive. Keep this window open while you play.
cd /d "%~dp0"
rem Plain .cdae shapes: the browser viewer (run_viewer) decodes them itself and reads plain only, while the server's
rem default zstd-compressed bodies (the game's own format) come out as "compressed bodies are not supported" — no
rem ground, roads or buildings. Set BNGE_CDAE_PLAIN=0 to trade that for the game's smaller shape memory instead.
if not defined BNGE_CDAE_PLAIN set "BNGE_CDAE_PLAIN=1"
if exist ".venv\Scripts\python.exe" goto run
echo The server is not installed yet. Running the installer first...
where py >nul 2>nul
if errorlevel 1 goto plainpython
py -3 install.py
goto checkinstall
:plainpython
python install.py
:checkinstall
if exist ".venv\Scripts\python.exe" goto run
echo.
echo The installer did not finish. Install Python 3.10+ from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH"), then double-click run_server.bat again.
pause
exit /b 1
:run
".venv\Scripts\python.exe" start.py %*
echo.
echo The server has stopped.
pause
