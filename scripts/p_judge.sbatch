#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
#SBATCH --job-name=twl_judge
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
set -e
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date) gpus=$CUDA_VISIBLE_DEVICES args: $*"
$PYV src/eval/judge.py --names ${1:-moshi_base,moshi_cot,moshi_cot_noasr,qwen2_audio,kimi_audio,llama2_7b_chat,gemma_7b_it} 2>&1 | filt
$PY src/eval/make_table.py | tee results/table2.md
echo "[$SLURM_JOB_NAME] end $(date)"
