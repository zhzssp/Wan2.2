#!/bin/bash
# VAE-only decode on the DIE layout. Does not run text or DiT.
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export ULYSSES_LAYOUT=die
export ULYSSES_WORLD="${ULYSSES_WORLD:-1}"
export ULYSSES_CPUS="${ULYSSES_CPUS:-32}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29891}"
export WAN_ENTRY=scripts/profile_vae_decode.py
export VAE_BENCH_MODE="${VAE_BENCH_MODE:-all}"
export ULYSSES_LOG_PREFIX="${ULYSSES_LOG_PREFIX:-outputs/vae_bench}"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export SAVE_FILE="${SAVE_FILE:-/home/share/sibowen/zhenghao/Wan2.2/outputs/vae_bench_unused.mp4}"

echo "VAE_BENCH mode=${VAE_BENCH_MODE} world=${ULYSSES_WORLD} cpus=${ULYSSES_CPUS} port=${MASTER_PORT} fold=${WAN_VAE_FOLD:-0} hsplit=${WAN_VAE_HSPLIT:-0}"

exec bash scripts/ti2v_5b_cpu_ulysses.sh
