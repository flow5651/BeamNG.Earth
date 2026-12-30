@echo off
rem BeamNG.Earth: start the world server with the recommended options.
rem Double-click this file, then start BeamNG.drive. Keep this window open while you play.
cd /d "%~dp0"
rem Plain .cdae shapes: the browser viewer (run_viewer) decodes them itself and reads plain only, while the server's
rem default zstd-compressed bodies (the game's own format) come out as "compressed bodies are not supported" — no
rem ground, roads or buildings. Set BNGE_CDAE_PLAIN=0 to trade that for the game's smaller shape memory instead.
if not defined BNGE_CDAE_PLAIN set "BNGE_CDAE_PLAIN=1"
rem Map data from the project's own server (beamng src/server) instead of Overture + OpenStreetMap. The default points
rem at the 2GIS provider of the locally running data server (node src/server/main.mjs, 127.0.0.1:8787/api/2gis), so
rem earthd's road tiles, areas and point objects come from 2GIS, not the merged Yandex/OSM stream. Set BNE_MAP_SERVER
rem to an empty string to turn it off and fall back to Overture + OSM. BNE_YANDEX_ROADS is the old name.
if not defined BNE_MAP_SERVER set "BNE_MAP_SERVER=http://127.0.0.1:8787/api/2gis"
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
