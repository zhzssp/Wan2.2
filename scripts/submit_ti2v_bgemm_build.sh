#!/bin/bash
# Rebuild libti2v_bgemm.so on a compute node. The login node has no SME.
set -euo pipefail
if ! grep -q sme /proc/cpuinfo; then
  echo "refusing to build: /proc/cpuinfo has no sme" >&2
  exit 1
fi
exec bash /home/share/sibowen/zhenghao/kutacc/ti2v/build.sh
