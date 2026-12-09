#!/bin/bash
# Rebuild libti2v_bgemm.so. Must run on a compute node: the cache uses -mcpu=native.
set -euo pipefail
if ! grep -q sme /proc/cpuinfo; then
  echo "refusing to build: /proc/cpuinfo has no sme" >&2
  exit 1
fi
SRC=/home/share/sibowen/zhenghao/SGLang_920F/kunpeng-main/scripts/kutacc_ti2v
BUILD=/home/share/sibowen/zhenghao/kutacc/ti2v/build
cmake -S "${SRC}" -B "${BUILD}"
cmake --build "${BUILD}" --parallel 8
cp -f "${BUILD}/libti2v_bgemm.so" /home/share/sibowen/zhenghao/kutacc/ti2v/libti2v_bgemm.so
nm -D /home/share/sibowen/zhenghao/kutacc/ti2v/libti2v_bgemm.so | grep ti2v_die_alltoall
echo BUILD_OK
