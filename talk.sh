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
# One previous session stays as haru-server.log.1 for debugging; older ones
# are gone. A session log that survives nothing is a log that teaches nothing.
[[ -s "$LOG" ]] && mv "$LOG" "$LOG.1"
: > "$LOG"

# Pre-flight the power gate before loading a multi-GB model. The server
# asks for the real grant; this only avoids spending the load for nothing.
# Gate unreachable or refusing is a "no" — never a silent start.
if [[ -n "${GATE_URL:-}" ]]; then
    if ! power=$("$PY" - "$GATE_URL" <<'PYEOF'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1].rstrip("/") + "/power", timeout=4) as r:
        power = json.load(r)
except Exception as exc:
    print("unreachable:%s" % exc); sys.exit(0)
voice = power.get("voice")
if voice is None:
    print("no-voice-channel")
elif voice.get("busy"):
    print("busy")
else:
    print("yes" if voice.get("allowed") else "no:" + voice.get("reason", ""))
PYEOF
    ); then
        echo "Gate nicht erreichbar - keine Sitzung (fail closed)." >&2
        exit 1
    fi
    case "$power" in
        yes) ;;
        busy) echo "Das Gate sagt: die eine Stimme-Sitzung ist belegt." >&2; exit 1 ;;
        no-voice-channel) echo "Das Gate hat keinen konfigurierten Stimme-Kanal (MODEL_VOICE)." >&2; exit 1 ;;
        unreachable:*) echo "Gate nicht erreichbar (${power#unreachable:}) - keine Sitzung." >&2; exit 1 ;;
        *) echo "Das Gate sagt nein: ${power#no:}" >&2; exit 1 ;;
    esac
fi

cleanup() {
    [[ -n "${SRV:-}" ]] && kill "$SRV" 2>/dev/null || true
    pkill -f "haru.sock" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

( cd "$HOME" && exec "$PY" -m haru_mlx.native --quantize 8 --language de --socket "$SOCK" \
    ${HARU_VERBOSE:+--verbose} ) >>"$LOG" 2>&1 &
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

# 2 ms input buffers glitch this device (spurious full-scale spikes keep the
# half-duplex turn from ever committing); 20 ms is where the meter is honest.
"$CLIENT" --socket "$SOCK" --buffer-ms 20 --margin-ms 15 "$@"
