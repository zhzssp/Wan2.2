#!/bin/bash
set -euo pipefail
cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH=/home/share/sibowen/zhenghao/Wan2.2
export PYTHONUNBUFFERED=1
source /home/share/sibowen/zhenghao/venv/wan-ti2v-py39/bin/activate
echo "START $(date -Is)"
echo "HOST $(hostname)"
python scripts/bench_t5_load.py
echo "DONE $(date -Is)"
