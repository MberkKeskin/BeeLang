#!/bin/bash
#SBATCH -J llama31-pretokenize
#SBATCH -A teknogrp6
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -C weka
#SBATCH -t 00:10:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

# --- Modules (match your training sbatch) ---
module purge
module load comp/python/miniconda3

# --- Conda from module (DON'T hardcode $HOME/miniconda3) ---
eval "$(conda shell.bash hook)"
conda activate tf-training || { echo "Conda env 'tf-training' not found"; exit 1; }

# --- Runtime env ---
export TOKENIZERS_PARALLELISM=false

# (Optional) If dataset/model is gated, ensure HF_TOKEN is exported in your environment
# export HF_TOKEN=...

# --- Paths & params ---
MODEL="meta-llama/Llama-3.1-8B"
RAW_DATA="./data/alpaca.jsonl"
TOK_OUT="./data/tokenized"
MAX_LEN=2048
NUM_PROC="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$TOK_OUT" logs

# Sanity prints
which python
python -V

python code/pre_tokenize.py \
  --model_name "$MODEL" \
  --dataset_path "$RAW_DATA" \
  --out_dir "$TOK_OUT" \
  --max_seq_length "$MAX_LEN" \
