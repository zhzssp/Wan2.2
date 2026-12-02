#!/bin/bash
set -eo pipefail
echo "START $(date -Is)"
echo "HOST $(hostname)"
set +u
source /etc/profile
set -u
module use /work_ssd/software/modulefile/
module load compiler/bisheng/5.2.0.2
CC=/work_ssd/software/soft/compiler/bisheng/5.2.0.2/bin/clang
ROOT=/home/share/sibowen/zhenghao
SRC=$ROOT/Wan2.2/scripts
BISHENG_LIB=/work_ssd/software/soft/compiler/bisheng/5.2.0.2/lib
export OMP_NUM_THREADS=32
export OMP_PROC_BIND=close
export OMP_PLACES=cores
echo "CC $($CC --version | head -n 1)"
$CC -O3 -fPIC -shared -march=armv8.6-a+sve+bf16 -fopenmp \
  -Wl,-rpath,"$BISHENG_LIB" \
  -o "$ROOT/libsve_sbgemm.so" "$SRC/sbgemm_sve.c"
$CC -O3 -march=armv8.6-a+sve+bf16 -o "$ROOT/test_sbgemm" "$SRC/test_sbgemm.c" \
  "$ROOT/libsve_sbgemm.so" -Wl,-rpath,"$ROOT" -Wl,-rpath,"$BISHENG_LIB" -lm
cp -f "$SRC/sbgemm_sve.c" "$ROOT/sbgemm_sve.c"
nm -D "$ROOT/libsve_sbgemm.so" | grep sbgemm_
export LD_LIBRARY_PATH="$BISHENG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$ROOT/test_sbgemm"
echo "DONE $(date -Is)"
