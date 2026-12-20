#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
source scripts/v3/env.sh
umask 077
if [[ "${1:-}" == --detach ]]; then
    shift
    log="$V3/logs/$(date -u '+%Y%m%dT%H%M%S')-$$.log"
    nohup setsid --wait python -u -m vol25.v3 "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" >"$V3/logs/last.pid.$$"
    mv "$V3/logs/last.pid.$$" "$V3/logs/last.pid"
    printf 'Superviseur %s\nJournal %s\n' "$pid" "$log"
    exit
fi
exec python -u -m vol25.v3 "$@"
