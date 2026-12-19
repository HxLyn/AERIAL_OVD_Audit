#!/usr/bin/env bash
set -euo pipefail
cd /opt/aerial-audit/LAE-DINO-clean/_p1_20261217
export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=1
stage(){ echo "$(date -Is) $1" | tee status; }
trap 'code=$?; echo "$(date -Is) stopped (line $LINENO; exit $code)" | tee -a status; exit "$code"' ERR
python -c 'from amend11 import verified;verified()'
if [ ! -f test/input.json ]; then
    stage CHECKING_RELEASE_AND_PREPARING
    python -u prepare11.py
fi
if [ ! -f test/exports.json ]; then
    stage INFERRING
    python -u execute11.py
fi
if [ ! -f test/final.json ]; then
    stage MATCHING_AND_BOOTSTRAPPING
    python -u match11.py
    stage FINAL_ANALYSIS
    python -u evaluate11.py
fi
sha256sum -c test/final.sha256
stage COMPLETE