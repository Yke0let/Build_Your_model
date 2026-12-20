source scripts/v2_env.sh
export AUDIT="$PWD/artifacts/v2_16000/audit_attribution"
export VISU="$PWD/reports/v2_16000/audit_attribution"
export TMPDIR="$AUDIT/tmp" XDG_CACHE_HOME="$AUDIT/cache" NUMBA_CACHE_DIR="$AUDIT/cache/numba" MPLCONFIGDIR="$AUDIT/cache/mpl" CUDA_CACHE_PATH="$AUDIT/cache/cuda" RUFF_CACHE_DIR="$AUDIT/cache/ruff"
export NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$AUDIT/logs" "$VISU"
