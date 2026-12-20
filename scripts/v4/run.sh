#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
source scripts/v4/env.sh
if [[ "${1:-}" == --detach ]]; then
    shift
    log="$V4/logs/$(date -u '+%Y%m%dT%H%M%S')-$$.log"
    nohup setsid --wait python -u -m vol25.v4 "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" >"$V4/logs/last.pid.$$"
    mv "$V4/logs/last.pid.$$" "$V4/logs/last.pid"
    printf 'Superviseur %s\nJournal %s\n' "$pid" "$log"
    exit
fi
exec python -u -m vol25.v4 "$@"
