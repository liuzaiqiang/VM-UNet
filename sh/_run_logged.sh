#!/usr/bin/env bash
# Supervise only the child launched by this script; preserve its real PID and exit status.
set -uo pipefail
log="$1"; shift
exec >>"$log" 2>&1
stem="${log%.log}"
printf '%s\n' "$$" >"$stem.supervisor.pid"
"$@" &
child=$!
printf '%s\n' "$child" >"$stem.pid"
printf '[PROCESS] start pid=%s supervisor=%s time=%s\n' "$child" "$$" "$(date -Is)"
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
while :; do
  if wait "$child"; then rc=0; break; else rc=$?; fi
  # A signal may interrupt wait before the child has exited.
  if kill -0 "$child" 2>/dev/null; then continue; fi
  break
done
trap - TERM INT
if (( rc >= 128 )); then
  printf '[PROCESS] exit=%s possible_signal=%s pid=%s time=%s\n' "$rc" "$((rc-128))" "$child" "$(date -Is)"
else
  printf '[PROCESS] exit=%s pid=%s time=%s\n' "$rc" "$child" "$(date -Is)"
fi
printf '%s\n' "$rc" >"$stem.exit.tmp"
mv -f "$stem.exit.tmp" "$stem.exit"
exit "$rc"
