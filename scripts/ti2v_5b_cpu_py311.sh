#!/bin/bash
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1
# KML 的 sbgemm_ 在这条 bf16 路径上会算出 NaN。只替换这一个符号。
export LD_PRELOAD="${LD_PRELOAD:-/home/share/sibowen/zhenghao/libsve_sbgemm.so}"

source /home/share/sibowen/zhenghao/venv/wan-ti2v-py311/bin/activate

echo "START $(date -Is)"
echo "HOST $(hostname) RANK ${RANK:-0}/${WORLD_SIZE:-1} THREADS ${OMP_NUM_THREADS}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'threads', torch.get_num_threads())"

SP_ARGS=()
if [[ "${WORLD_SIZE:-1}" -gt 1 ]]; then
  SP_ARGS+=(--ulysses_size "${WORLD_SIZE}")
fi

ENTRY="${WAN_ENTRY:-scripts/ti2v_py311_generate.py}"
CMD=(
  python "${ENTRY}"
  --task ti2v-5B
  --size 1280*704
  --ckpt_dir /home/share/sibowen/zhenghao/Wan2.2-TI2V-5B
  --offload_model True
  --convert_model_dtype
  --t5_cpu
  --frame_num 5
  --sample_steps 1
  --sample_solver unipc
  --base_seed 42
  --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage"
  --save_file "${SAVE_FILE:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_py311.mp4}"
)
if [[ ${#SP_ARGS[@]} -gt 0 ]]; then
  CMD+=("${SP_ARGS[@]}")
fi
"${CMD[@]}"

echo "DONE $(date -Is)"
