#!/usr/bin/env bash
# From WSL, run: bash Start-CleanRun.sh [--resume]
set -euo pipefail
repo="$(cd "$(dirname "$0")" && pwd)"
base="${BUZBY_VERIFY_ROOT:-$HOME/buzby-coursework-verification}"
venv="$base/environment"
mkdir -p "$base"
exec 9>"$base/run.lock"
flock -n 9 || { echo "A verification is already running in $base." >&2; exit 1; }
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --resume ) ]]; then
    echo "Usage: bash Start-CleanRun.sh [--resume]" >&2
    exit 2
fi
if [[ -d "$base/run" && $# -eq 0 ]] && [[ -n "$(ls -A "$base/run")" ]]; then
    echo "Existing verification run. Use --resume or choose another BUZBY_VERIFY_ROOT." >&2
    exit 2
fi
if [[ ! -x "$venv/bin/python" ]]; then
    python3.12 -m venv "$venv"
fi
"$venv/bin/python" -m pip install -r "$repo/requirements-tested.txt" 'tensorflow[and-cuda]==2.21.0' nbclient ipykernel
site="$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for lib in "$site"/nvidia/*/lib; do
    [[ -d "$lib" ]] && LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
done
if [[ -d "$site/nvidia/cuda_nvcc" ]]; then
    export PATH="$site/nvidia/cuda_nvcc/bin:$PATH"
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$site/nvidia/cuda_nvcc"
fi
"$venv/bin/python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "GPU unavailable in this environment"'
"$venv/bin/python" -u "$repo/clean_run.py" "$base/run" "$@" 2>&1 | tee -a "$base/progress.log"
