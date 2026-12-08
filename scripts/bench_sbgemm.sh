#!/bin/bash
# Baseline vs optimized sbgemm_ on one compute-node NUMA.
# Uses every online core of NUMA 0 except the last, which AGENT.md records
# as the OS-reserved core. A and B stay on that NUMA's DDR.
set -uo pipefail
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
export LD_LIBRARY_PATH="$BISHENG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

part=$(awk -F: '/CPU part/ {gsub(/ /,"",$2); print $2; exit}' /proc/cpuinfo)
echo "CPU_PART $part"
echo "NPROC $(nproc)"

node=0
cpus=()
while IFS= read -r cpu; do
    cpus+=("$cpu")
done < <(ls -d /sys/devices/system/node/node${node}/cpu[0-9]* | sed 's#.*/cpu##' | sort -n)
if [[ ${#cpus[@]} -lt 2 ]]; then
    echo "NO_NODE_CPUS" >&2
    exit 1
fi
os_core=${cpus[${#cpus[@]}-1]}
unset 'cpus[${#cpus[@]}-1]'
bind=$(IFS=,; echo "${cpus[*]}")
places=""
for cpu in "${cpus[@]}"; do
    places+="{$cpu},"
done
places=${places%,}
export OMP_NUM_THREADS=${#cpus[@]}
export OMP_PROC_BIND=close
export OMP_PLACES="$places"
export OMP_DYNAMIC=false
export OMP_WAIT_POLICY=active
echo "OS_CORE_SKIP $os_core"
echo "THREADS $OMP_NUM_THREADS"
echo "BIND $bind"

run() {
    if command -v numactl >/dev/null 2>&1; then
        numactl --physcpubind="$bind" --membind="$node" "$@"
    else
        echo "NO_NUMACTL"
        "$@"
    fi
}

echo "CC $($CC --version | head -n 1)"
$CC -O3 -fPIC -shared -march=armv8.6-a+sve+bf16 -fopenmp \
    -Wl,-rpath,"$BISHENG_LIB" \
    -o "$ROOT/libsve_sbgemm_base.so" "$ROOT/sbgemm_sve_baseline.c" || exit 1
$CC -O3 -march=armv8.6-a+sve+bf16 -o "$ROOT/bench_sbgemm_base" "$SRC/bench_sbgemm.c" \
    "$ROOT/libsve_sbgemm_base.so" -Wl,-rpath,"$ROOT" -Wl,-rpath,"$BISHENG_LIB" -lm || exit 1
$CC -O3 -fPIC -shared -march=armv8.6-a+sve+bf16 -fopenmp \
    -Wl,-rpath,"$BISHENG_LIB" \
    -o "$ROOT/libsve_sbgemm_opt.so" "$SRC/sbgemm_sve.c" || exit 1
$CC -O3 -march=armv8.6-a+sve+bf16 -o "$ROOT/bench_sbgemm_opt" "$SRC/bench_sbgemm.c" \
    "$ROOT/libsve_sbgemm_opt.so" -Wl,-rpath,"$ROOT" -Wl,-rpath,"$BISHENG_LIB" -lm || exit 1
$CC -O3 -march=armv8.6-a+sve+bf16 -o "$ROOT/test_sbgemm_opt" "$SRC/test_sbgemm.c" \
    "$ROOT/libsve_sbgemm_opt.so" -Wl,-rpath,"$ROOT" -Wl,-rpath,"$BISHENG_LIB" -lm || exit 1

echo "===== BASELINE ====="
run "$ROOT/bench_sbgemm_base" 2>&1
base_rc=$?
echo "BASELINE_RC $base_rc"

echo "===== OPT SELFTEST ====="
run "$ROOT/test_sbgemm_opt" 2>&1
test_rc=$?
echo "OPT_SELFTEST_RC $test_rc"

echo "===== OPT ====="
run "$ROOT/bench_sbgemm_opt" 2>&1
opt_rc=$?
echo "OPT_RC $opt_rc"

if [[ $test_rc -eq 0 && $opt_rc -eq 0 ]]; then
    cp -f "$ROOT/libsve_sbgemm_opt.so" "$ROOT/libsve_sbgemm.so"
    cp -f "$SRC/sbgemm_sve.c" "$ROOT/sbgemm_sve.c"
    echo "INSTALLED $ROOT/libsve_sbgemm.so"
fi
echo "DONE $(date -Is)"
exit $(( base_rc || test_rc || opt_rc ))
