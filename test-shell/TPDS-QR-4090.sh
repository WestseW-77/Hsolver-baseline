env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 ./TPDS-householderQR-main/build/tc_sgeqrf 16384 16384 512
env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 ./TPDS-householderQR-main/build/tc_sgeqrf 20480 20480 512
env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 ./TPDS-householderQR-main/build/tc_sgeqrf 24576 24576 512
env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 ./TPDS-householderQR-main/build/tc_sgeqrf 28672 28672 512
env -u LD_PRELOAD NVIDIA_TF32_OVERRIDE=0 ./TPDS-householderQR-main/build/tc_sgeqrf 32768 32768 512
