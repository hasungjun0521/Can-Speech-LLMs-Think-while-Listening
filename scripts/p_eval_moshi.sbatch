#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
#SBATCH --job-name=twl_evalmoshi
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
set -e
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date) gpus=$CUDA_VISIBLE_DEVICES args: $*"
# usage: sbatch p_eval_moshi.sbatch [ckpt:name ...]
SPECS="${*:-base:moshi_base ckpt/moshi_cot/final:moshi_cot ckpt/moshi_cot_noasr/final:moshi_cot_noasr}"
for spec in $SPECS; do
  ck=${spec%%:*}; nm=${spec##*:}
  $PY src/eval/infer_moshi.py --ckpt $ck --name $nm 2>&1 | filt
  $PY src/eval/transcribe.py --name $nm 2>&1 | filt
done
echo "[$SLURM_JOB_NAME] end $(date)"
