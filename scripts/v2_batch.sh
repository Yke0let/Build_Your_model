#!/usr/bin/env bash
# Lancer depuis la racine du projet. Allocation héritée de la session ou de sbatch.
set -euo pipefail
[[ -f src/vol25/v2/runner.py && -x .venv-clean/bin/python ]] || {
  printf '%s\n' 'Exécuter depuis la racine du projet.' >&2
  exit 2
}
out="$PWD/artifacts/v2_16000"
mkdir -p "$out"/{logs,tmp,cache}
source scripts/v2_env.sh
export NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
cmd=("$PWD/.venv-clean/bin/python" -m vol25.v2)
if [[ ${1:-} == --detach ]]; then
  shift
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    printf '%s\n' 'Dans une allocation Slurm, utiliser le mode premier plan.' >&2
    exit 2
  fi
  log=$(mktemp "$out/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")
  nohup setsid "${cmd[@]}" "$@" </dev/null >"$log" 2>&1 &
  pid=$!
  printf '%s\n' "$pid" >"$log.pid"
  printf 'PID %s, journal %s\n' "$pid" "$log"
  exit 0
fi
exec "${cmd[@]}" "$@"
