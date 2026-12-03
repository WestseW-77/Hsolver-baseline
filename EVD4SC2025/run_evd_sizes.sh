#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVD_BIN="${SCRIPT_DIR}/build-hopper-sm90-cuda12.8/src/EVD/myEVD"

source /opt/intel/oneapi/mkl/latest/env/vars.sh
export PATH="/usr/local/cuda-12.8/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"

if [[ ! -x "${EVD_BIN}" ]]; then
  echo "EVD executable not found: ${EVD_BIN}" >&2
  echo "Build it before running this script." >&2
  exit 1
fi

"${EVD_BIN}" 8192 32 1024
"${EVD_BIN}" 12288 32 1024
"${EVD_BIN}" 16384 32 1024
"${EVD_BIN}" 20480 32 1024
"${EVD_BIN}" 24576 32 1024
"${EVD_BIN}" 28672 32 1024
"${EVD_BIN}" 32768 32 1024
