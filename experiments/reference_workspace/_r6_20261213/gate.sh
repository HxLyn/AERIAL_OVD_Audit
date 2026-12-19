#!/bin/bash
set -eu
cd "$(dirname "$0")"; export PATH=/opt/conda/envs/lae_torch2/bin:$PATH OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify_di.py val
while [[ -d /proc/1524997 ]] && grep -aq 'get_dior.py' /proc/1524997/cmdline; do sleep 30;done
if [[ ! -f dior.downloaded ]];then python get_dior_retry.py >logs/download_retry 2>&1;fi
python verify_di.py test
