export PATH="$PWD/.venv-clean/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/V25_LAB_16000:$PWD"
export V4="$PWD/artifacts/v4_motifs" V4DOC="$PWD/docs/v4_motifs" V4WEB="$PWD/reports/v4_motifs"
export TMPDIR="$V4/tmp" XDG_CACHE_HOME="$V4/cache" NUMBA_CACHE_DIR="$V4/cache/numba" MPLCONFIGDIR="$V4/cache/mpl" CUDA_CACHE_PATH="$V4/cache/cuda" RUFF_CACHE_DIR="$V4/cache/ruff"
export TORCH_HOME="$V4/cache/torch" TORCHINDUCTOR_CACHE_DIR="$V4/cache/inductor" TRITON_CACHE_DIR="$V4/cache/triton"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers" CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$V4/logs" "$V4WEB" "$V4DOC"
export NODE_V4="$PWD/.venv-qa/lib/python3.13/site-packages/playwright/driver/node"
