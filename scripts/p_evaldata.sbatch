#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
#SBATCH --job-name=twl_evaldata
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
# SRQA eval set: LLM rewrite (A.6 prompts) + Kokoro TTS -> data/srqa/
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
set -e
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date)"
$PYV src/eval/build_srqa.py --model $LLAMA31_8B 2>&1 | filt
$PY src/eval/srqa_tts.py 2>&1 | filt
echo "[$SLURM_JOB_NAME] end $(date)"
