#!/bin/bash
set -euo pipefail
ROOT=/home/share/sibowen/zhenghao/Wan2.2
mkdir -p "${ROOT}/outputs"
cd "${ROOT}"
exec dsub \
  -n wan_ti2v_die_ffn_gloo \
  -q q_hpcapp \
  -R "cpu=128;mem=262144MB" \
  -T 14400 \
  --cwd "${ROOT}" \
  -oo "${ROOT}/outputs/ulysses_kutacc_f5_s1_die_ffn_gloo.out" \
  -eo "${ROOT}/outputs/ulysses_kutacc_f5_s1_die_ffn_gloo.err" \
  bash scripts/ti2v_5b_cpu_ulysses_kutacc_die_ffn.sh
