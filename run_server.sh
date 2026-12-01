#!/usr/bin/env bash
# BeamNG.Earth: start the world server with the recommended options.
# Run it, then start BeamNG.drive. Keep this terminal open while you play.
cd "$(dirname "$0")" || exit 1
# The browser viewer (run_viewer.sh) decodes the shape files itself and reads plain .cdae only; the server's default
# zstd-compressed bodies (the game's own format) come out as "compressed bodies are not supported" — no ground,
# roads or buildings. Plain shapes are readable by both the game and the viewer. Set BNGE_CDAE_PLAIN=0 to trade
# that for the game's smaller shape memory on long fast drives.
export BNGE_CDAE_PLAIN="${BNGE_CDAE_PLAIN:-1}"
# Map data from the project's own server (beamng src/server) instead of Overture + OpenStreetMap. The default points
# at the locally running data server (node src/server/main.mjs, 127.0.0.1:8787); an explicit empty value
# (BNE_MAP_SERVER="") turns it off and falls back to Overture + OSM. BNE_YANDEX_ROADS is the old name.
export BNE_MAP_SERVER="${BNE_MAP_SERVER-http://127.0.0.1:8787}"
if [ ! -x .venv/bin/python ]; then
    echo "The server is not installed yet. Running the installer first..."
    python3 install.py || exit 1
fi
exec .venv/bin/python start.py "$@"
