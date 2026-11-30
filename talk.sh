#!/bin/bash
# One Haru conversation: fresh server, client, clean shutdown.
# Usage: ./talk.sh [client options, e.g. --guidance 1.8 --full-duplex]
set -euo pipefail

ROOT="$HOME/Projects/haru-4b"
SOCK="$ROOT/haru.sock"
LOG="$ROOT/haru-server.log"
CLIENT="$ROOT/haru_mlx/swift/.build/haru-client"
PY="$ROOT/.venv/bin/python"

pkill -f "haru.sock" 2>/dev/null || true
sleep 0.5
rm -f "$SOCK"
: > "$LOG"

cleanup() {
    [[ -n "${SRV:-}" ]] && kill "$SRV" 2>/dev/null || true
    pkill -f "haru.sock" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

( cd "$HOME" && exec "$PY" -m haru_mlx.native --quantize 8 --language de --socket "$SOCK" ) >>"$LOG" 2>&1 &
SRV=$!

for _ in $(seq 1 120); do
    grep -q "ready on" "$LOG" 2>/dev/null && break
    if ! kill -0 "$SRV" 2>/dev/null; then
        echo "Server ist beim Start abgebrochen:" >&2
        tail -n 20 "$LOG" >&2
        exit 1
    fi
    sleep 0.5
done
if ! grep -q "ready on" "$LOG"; then
    echo "Server wurde nicht bereit (60 s):" >&2
    tail -n 20 "$LOG" >&2
    exit 1
fi

"$CLIENT" --socket "$SOCK" "$@"
