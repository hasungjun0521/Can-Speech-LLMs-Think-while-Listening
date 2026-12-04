#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
#SBATCH --job-name=twl_s3
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
set -e
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date) gpus=$CUDA_VISIBLE_DEVICES args: $*"
# usage: sbatch p_s3.sbatch <shard>
$PY src/data/s3_tts_mimi.py --shard $1 --nshard 2 --out_dir data/train 2>&1 | filt
echo "[$SLURM_JOB_NAME] end $(date)"
