#!/bin/bash
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=32
export PYTHONUNBUFFERED=1

source /home/share/sibowen/zhenghao/venv/wan-ti2v-py311/bin/activate

echo "START $(date -Is)"
echo "HOST $(hostname)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'threads', torch.get_num_threads())"

python scripts/ti2v_py311_generate.py \
  --task ti2v-5B \
  --size 1280*704 \
  --ckpt_dir /home/share/sibowen/zhenghao/Wan2.2-TI2V-5B \
  --offload_model True \
  --convert_model_dtype \
  --t5_cpu \
  --frame_num 5 \
  --sample_steps 4 \
  --sample_solver unipc \
  --base_seed 42 \
  --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage" \
  --save_file /home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s4_py311.mp4

echo "DONE $(date -Is)"
