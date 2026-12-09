#!/bin/bash
set -euo pipefail
ROOT=/home/share/sibowen/zhenghao/Wan2.2
mkdir -p "${ROOT}/outputs"
cd "${ROOT}"
exec dsub \
  -n ti2v_bgemm_build \
  -q q_hpcapp \
  -R "cpu=32;mem=32768MB" \
  -T 3600 \
  --cwd /home/share/sibowen/zhenghao/kutacc \
  -oo "${ROOT}/outputs/ti2v_bgemm_build.out" \
  -eo "${ROOT}/outputs/ti2v_bgemm_build.err" \
  bash "${ROOT}/scripts/submit_ti2v_bgemm_build.sh"
