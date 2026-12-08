#!/bin/bash
# Four-rank Ulysses, packed bf16 attention GEMM, and the TI2V flash kernel.
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export ULYSSES_WORLD="${ULYSSES_WORLD:-4}"
export ULYSSES_CPUS="${ULYSSES_CPUS:-128}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29841}"
export SAVE_FILE="${SAVE_FILE:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses${ULYSSES_WORLD}_kutacc.mp4}"
export WAN_SAVE_LATENT="${WAN_SAVE_LATENT:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses${ULYSSES_WORLD}_kutacc_latent.pt}"
export ULYSSES_LOG_PREFIX="${ULYSSES_LOG_PREFIX:-outputs/ulysses_kutacc_f5_s1}"
export TI2V_E2E_SUMMARY="${TI2V_E2E_SUMMARY:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ulysses_kutacc_f5_s1_summary.txt}"
export WAN_ENTRY="${WAN_ENTRY:-scripts/ti2v_kutacc_e2e.py}"
export TI2V_BGEMM_LIB="${TI2V_BGEMM_LIB:-/home/share/sibowen/zhenghao/kutacc/ti2v/libti2v_bgemm.so}"
export TI2V_FLASH=1
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0

echo "ULYSSES_KUTACC world=${ULYSSES_WORLD} cpus=${ULYSSES_CPUS} port=${MASTER_PORT}"
echo "ULYSSES_KUTACC lib=${TI2V_BGEMM_LIB}"
echo "ULYSSES_KUTACC save=${SAVE_FILE}"
echo "ULYSSES_KUTACC summary=${TI2V_E2E_SUMMARY}"

exec bash scripts/ti2v_5b_cpu_ulysses.sh
