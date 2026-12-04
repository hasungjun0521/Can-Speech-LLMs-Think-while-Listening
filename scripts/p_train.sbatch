#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
#SBATCH --job-name=twl_train
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
set -e
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date) gpus=$CUDA_VISIBLE_DEVICES args: $*"
# usage: sbatch p_train.sbatch <out_dir> [--no_asr]
$E/twl/bin/torchrun --nproc_per_node=2 src/train/sft.py --data data/train --out $1 "${@:2}" 2>&1 | filt
echo "[$SLURM_JOB_NAME] end $(date)"
