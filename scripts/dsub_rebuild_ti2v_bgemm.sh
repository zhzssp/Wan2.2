#!/bin/bash
set -euo pipefail
ROOT=/home/share/sibowen/zhenghao/Wan2.2
mkdir -p "${ROOT}/outputs"
cd "${ROOT}"
exec dsub \
  -n ti2v_bgemm_rebuild \
  -q q_hpcapp \
  -R "cpu=32;mem=32768MB" \
  -T 3600 \
  --cwd "${ROOT}" \
  -oo "${ROOT}/outputs/ti2v_bgemm_rebuild.out" \
  -eo "${ROOT}/outputs/ti2v_bgemm_rebuild.err" \
  bash scripts/rebuild_ti2v_bgemm.sh
