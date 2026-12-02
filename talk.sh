#!/bin/bash
# One conversation with the house: voice server, client, clean shutdown.
# The default server is the CHAIN (2026-12-01 decision,
# fluxibri_core/docs/decisions.md): Vosk ear and tiny-voca-de mouth on the
# Pi 5, the brain routed by the power gate — no model loads on this machine.
# --native selects the retired end-to-end Haru server, kept as fallback.
# Usage: ./talk.sh [--native] [client options, e.g. --half-duplex --voice x.wav]
set -euo pipefail

ROOT="$HOME/Projects/haru-4b"
LOG="$ROOT/voice-server.log"
CLIENT="$ROOT/haru_mlx/swift/.build/haru-client"
PY="$ROOT/.venv/bin/python"

MODE=chain
[[ "${1:-}" == "--native" ]] && { MODE=native; shift; }

pkill -f "haru_mlx.guenther|haru_mlx.haru_server" 2>/dev/null || true
sleep 0.5
# One previous session stays as voice-server.log.1 for debugging; older
# ones are gone. A log that survives nothing is a log that teaches nothing.
[[ -s "$LOG" ]] && mv "$LOG" "$LOG.1"
: > "$LOG"

TMP="${TMPDIR:-/tmp}"
if [[ "$MODE" == native ]]; then
  # The retired path pre-flights the gate by hand, because loading 9.8 GB of
  # weights into a house without sun was the mistake the chain exists to
  # make impossible. The chain asks the gate itself, per session.
  GATE="${GATE_URL:-http://127.0.0.1:8091}"
  V=$(curl -s -m 3 "$GATE/power" 2>/dev/null | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("voice",{}).get("allowed"))' 2>/dev/null || echo None)
  [[ "$V" == "True" ]] || { echo "gate: voice nicht erlaubt ($V) — kein Modell wird geladen"; exit 1; }
  SOCK="${HARU_SOCKET:-$TMP/haru.sock}"
  HARU_SOCKET="$SOCK" "$PY" -m haru_mlx.haru_server >>"$LOG" 2>&1 &
else
  SOCK="${CHAIN_SOCKET:-$TMP/voice.sock}"
  CHAIN_SOCKET="$SOCK" "$PY" -u -m haru_mlx.guenther >>"$LOG" 2>&1 &
fi

# Readiness = a CONNECTABLE socket, not an existing file: a killed server
# leaves its corpse in $TMPDIR, and -S alone let the client dial the dead
# file while the fresh server was still binding (2026-12-02, the readiness
# race that fed our own cleanup pkill a healthy child).
READY=""
for _ in $(seq 1 15); do
  if .venv/bin/python - "$SOCK" <<'PYX' >/dev/null 2>&1
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(1)
s.connect(sys.argv[1])
PYX
  then READY=1; break; fi
  sleep 1
done
[[ -n "$READY" ]] || { echo "server antwortet nicht auf $SOCK (siehe $LOG)"; exit 1; }

"$CLIENT" --socket "$SOCK" "$@" || true
pkill -f "haru_mlx.guenther|haru_mlx.haru_server" 2>/dev/null || true
echo "Protokoll: $LOG"
