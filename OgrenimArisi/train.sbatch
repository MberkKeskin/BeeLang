#!/bin/bash
#SBATCH -J llama31-8b-h100
#SBATCH -A teknogrp6
#SBATCH -p kolyoz-cuda
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -C H200
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

# --- Modules (match what you see interactively) ---
module purge
module load comp/python/miniconda3
module load apps/truba-ai/gpu-2024.0
module load lib/cuda/12.4

# --- Conda from module (DON'T hardcode $HOME/miniconda3) ---
eval "$(conda shell.bash hook)"
conda activate tf-training || { echo "Conda env 'tf-training' not found"; exit 1; }

# --- Runtime env (H100/NCCL-friendly) ---
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export NCCL_IB_HCA=mlx5
export NCCL_NVLS_ENABLE=1
export CUDA_DEVICE_MAX_CONNECTIONS=2
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONUNBUFFERED=1


# --- Paths ---
MODEL="meta-llama/Llama-3.1-8B"
DATA="./data/tokenized"
OUT="./checkpoints"

mkdir -p "$(dirname "$OUT")" logs

# Sanity prints (helpful in logs)
which python
python -V
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda)"

# --- Run (use module form so we don't rely on the torchrun shim) ---

  python -u code/training.py \
  --model "$MODEL" \
  --out_dir "$OUT" \
  --num_train_epochs 60 --batch_size 64 --max_grad_norm 64 \
  --micro_batch_size 1 --max_seq_len 2048 --auto_micro_batch \
  --learning_rate 1e-5 --weight_decay 0.05 \
  --lr_schedule cosine_restart --warmup_ratio 0.02 --num_cycles 8 \
  --save_steps 250 --log_steps 25 --resume \
  --bf16 \
  --use_lora \
  --lora_target q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj \
  --eval_ratio 0.05 --eval_every 500 --early_stop_patience 10 \
  --save_best --load_best_at_end \
  --loader_safe
