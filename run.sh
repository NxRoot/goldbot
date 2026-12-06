#!/bin/sh
# Start Goldbot. Mode comes from .env (MODE=paper|demo|live); default is paper.
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
exec .venv/bin/python -m goldbot
