#!/bin/bash
#SBATCH --job-name=twl_rewrite
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
# usage: sbatch scripts/stage2_rewrite.sbatch <shard>
source /home/DLApplication/jun/twl/env.sh
cd $TWL
SHARD=$1
echo "[stage2] shard $SHARD job $SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES start $(date)"
$PYV src/data/s2_rewrite.py --model $LLAMA31_8B --shard $SHARD --nshard 2 --out data/cot_rewritten.jsonl 2>&1 \
  | grep --line-buffered -v -E "INFO|it/s\]"
echo "[stage2] shard $SHARD exit ${PIPESTATUS[0]} $(date)"
