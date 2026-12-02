#!/usr/bin/env bash
set -euo pipefail

qr_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../TPDS-householderQR-main" && pwd)
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

nb=512
for ((n=16384; n<=32768; n+=4096)); do
    printf '\n=== TPDS-QR blocked FP32: %dx%d, nb=%d ===\n' "$n" "$n" "$nb"
    env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 \
        "$qr_dir/build/tc_sgeqrf" "$n" "$n" "$nb"
done
