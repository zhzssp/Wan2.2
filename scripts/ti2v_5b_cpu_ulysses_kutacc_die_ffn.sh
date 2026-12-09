#!/bin/bash
# 5-frame 1-step e2e: packed FFN GEMM, gloo all-to-all.
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export ULYSSES_LOG_PREFIX=outputs/ulysses_kutacc_f5_s1_die_ffn_gloo
export SAVE_FILE=/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses4_kutacc_die_ffn_gloo.mp4
export WAN_SAVE_LATENT=/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_ulysses4_kutacc_die_ffn_gloo_latent.pt
export TI2V_E2E_SUMMARY=/home/share/sibowen/zhenghao/Wan2.2/outputs/ulysses_kutacc_f5_s1_die_ffn_gloo_summary.txt
export MASTER_PORT=29895

exec bash scripts/ti2v_5b_cpu_ulysses_kutacc_die.sh
