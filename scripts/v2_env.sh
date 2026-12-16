# À charger depuis la racine avec source scripts/v2_env.sh
export PATH="$PWD/.venv-clean/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/V25_LAB_16000:$PWD"
export TMPDIR="$PWD/artifacts/v2_16000/tmp"
export XDG_CACHE_HOME="$PWD/artifacts/v2_16000/cache"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
