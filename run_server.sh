#!/usr/bin/env bash
# BeamNG.Earth: start the world server with the recommended options.
# Run it, then start BeamNG.drive. Keep this terminal open while you play.
cd "$(dirname "$0")" || exit 1
# The browser viewer (run_viewer.sh) decodes the shape files itself and reads plain .cdae only; the server's default
# zstd-compressed bodies (the game's own format) come out as "compressed bodies are not supported" — no ground,
# roads or buildings. Plain shapes are readable by both the game and the viewer. Set BNGE_CDAE_PLAIN=0 to trade
# that for the game's smaller shape memory on long fast drives.
export BNGE_CDAE_PLAIN="${BNGE_CDAE_PLAIN:-1}"
if [ ! -x .venv/bin/python ]; then
    echo "The server is not installed yet. Running the installer first..."
    python3 install.py || exit 1
fi
exec .venv/bin/python start.py "$@"
