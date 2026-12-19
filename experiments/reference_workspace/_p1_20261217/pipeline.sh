#!/usr/bin/env bash
set -euo pipefail
cd /opt/aerial-audit/LAE-DINO-clean/_p1_20261217
export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=1
stage(){ echo "$(date -Is) $1" | tee status; }
trap 'echo "$(date -Is) stopped (line $LINENO; exit $?)" | tee -a status' ERR
if [ ! -f archive.ok ]; then
    stage FETCHING
    flock fetch.lock bash -c 'if [ ! -f archive.ok ]; then python -u fetch.py; fi'
fi
if [ ! -f overlap.json ]; then
    stage AUDITING
    python -u audit.py test
fi
if [ ! -f test/input.json ]; then
    stage CHECKING_RELEASE_AND_PREPARING
    python -u prepare.py
fi
if [ ! -f test/exports.json ]; then
    stage INFERRING
    python -u execute.py
fi
if [ ! -f test/final.json ]; then
    stage MATCHING_AND_BOOTSTRAPPING
    python -u match.py test
    stage FINAL_ANALYSIS
    python -u evaluate.py
fi
sha256sum -c test/final.sha256
stage COMPLETE