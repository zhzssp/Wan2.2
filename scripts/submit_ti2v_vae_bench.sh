#!/bin/bash
# Submit a VAE-only decode. The exports are written into the job command so
# Donau does not have to forward the submitter's environment.
set -euo pipefail
ROOT=/home/share/sibowen/zhenghao/Wan2.2
mkdir -p "${ROOT}/outputs"
cd "${ROOT}"
NAME="${VAE_JOB_NAME:-wan_vae_bench}"
LOG="${VAE_LOG_TAG:-vae_bench}"
WORLD="${ULYSSES_WORLD:-1}"
CPUS="${ULYSSES_CPUS:-32}"
MODE="${VAE_BENCH_MODE:-all}"
PORT="${MASTER_PORT:-29891}"
PREFIX="${ULYSSES_LOG_PREFIX:-outputs/vae_bench}"
FOLD="${WAN_VAE_FOLD:-0}"
HSPLIT="${WAN_VAE_HSPLIT:-0}"
LAST="${WAN_VAE_CHANNELS_LAST:-0}"
exec dsub \
  -n "${NAME}" \
  -q q_hpcapp \
  -R "cpu=${VAE_JOB_CPUS:-128};mem=${VAE_JOB_MEM:-131072MB}" \
  -T 14400 \
  --cwd "${ROOT}" \
  -oo "${ROOT}/outputs/${LOG}.out" \
  -eo "${ROOT}/outputs/${LOG}.err" \
  bash -c "export ULYSSES_WORLD=${WORLD} ULYSSES_CPUS=${CPUS} VAE_BENCH_MODE=${MODE} MASTER_PORT=${PORT} ULYSSES_LOG_PREFIX=${PREFIX} WAN_VAE_FOLD=${FOLD} WAN_VAE_HSPLIT=${HSPLIT} WAN_VAE_CHANNELS_LAST=${LAST}; exec bash scripts/ti2v_vae_bench.sh"
