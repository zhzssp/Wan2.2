#!/bin/bash
# Same 5-frame, 1-step Ulysses run, with 4 ranks pinned to one DIE.
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export ULYSSES_LAYOUT=die
export ULYSSES_WORLD=4
# Height split matched the single-rank decode to 5.5e-6. Folding conv3d
# into conv2d was only about 5% and is left off.
export WAN_VAE_HSPLIT=1
export WAN_VAE_FOLD=0
export ULYSSES_CPUS="${ULYSSES_CPUS:-128}"
export MASTER_PORT="${MASTER_PORT:-29871}"
export SAVE_FILE="${SAVE_FILE:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses4_kutacc_die.mp4}"
export WAN_SAVE_LATENT="${WAN_SAVE_LATENT:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses4_kutacc_die_latent.pt}"
export ULYSSES_LOG_PREFIX="${ULYSSES_LOG_PREFIX:-outputs/ulysses_kutacc_f5_s1_die}"
export TI2V_E2E_SUMMARY="${TI2V_E2E_SUMMARY:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ulysses_kutacc_f5_s1_die_summary.txt}"

exec bash scripts/ti2v_5b_cpu_ulysses_kutacc.sh
