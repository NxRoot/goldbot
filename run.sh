#!/bin/sh
# Start Goldbot (macOS, Linux, Raspberry Pi). Mode comes from .env (MODE=paper|demo|live).
# Waits for the network, restarts the bot if it crashes, stops on Ctrl-C.
cd "$(dirname "$0")" || exit 1

PY=${PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || { echo "python3 not found: sudo apt install python3 python3-venv"; exit 1; }

# --- virtualenv + dependencies (re-installed only when requirements.txt changes)
if [ ! -x .venv/bin/python ]; then
    "$PY" -m venv .venv || { echo "venv failed: sudo apt install python3-venv"; exit 1; }
fi
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
    echo "Installing dependencies..."
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }
    touch .venv/.installed
fi

wait_for_network() {
    until .venv/bin/python -c "import socket; socket.getaddrinfo('api-capital.backend-capital.com', 443)" 2>/dev/null; do
        echo "$(date '+%H:%M:%S') waiting for network / DNS..."
        sleep 5
    done
}

stop=0
trap 'stop=1; [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null' INT TERM

fast_fails=0
while [ "$stop" -eq 0 ]; do
    wait_for_network
    started=$(date +%s)
    .venv/bin/python -m goldbot &
    pid=$!
    wait "$pid"; code=$?
    # a signal interrupts `wait`: wait again so the bot can shut down cleanly
    while kill -0 "$pid" 2>/dev/null; do wait "$pid"; code=$?; done
    [ "$stop" -eq 1 ] || [ "$code" -eq 0 ] && break
    if [ $(( $(date +%s) - started )) -lt 30 ]; then
        fast_fails=$((fast_fails + 1))
        # e.g. bad credentials or a config error: do not spin forever
        [ "$fast_fails" -ge 5 ] && { echo "Bot keeps failing at startup - giving up. See the error above."; exit 1; }
    else
        fast_fails=0
    fi
    echo "$(date '+%H:%M:%S') bot exited with code $code - restarting in 10s"
    sleep 10
done
