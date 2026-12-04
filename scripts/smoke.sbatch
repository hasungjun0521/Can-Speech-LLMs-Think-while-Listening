#!/bin/bash
#SBATCH --job-name=twl_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
source /home/DLApplication/jun/twl/env.sh
cd $TWL
set -o pipefail; set -e
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
rm -rf ckpt/smoke results/smoke_* results/qwen2_audio/smoke.* results/kimi_audio/smoke.*
TR="$E/twl/bin/torchrun --nproc_per_node=2 src/train/sft.py --data data/train_smoke --holdout 0 --out ckpt/smoke --mb 8 --global_batch 32 --log_every 1 --save_every 4"
echo "== 1. train 4 steps + save $(date)"
$TR --max_steps_this_run 4 --export_at_end 0 2>&1 | filt
echo "== 2. resume + 1 step + export $(date)"
$TR --max_steps_this_run 1 --export_at_end 1 2>&1 | filt
ls ckpt/smoke/final; du -sh ckpt/smoke/*
echo "== 3. eval-side smoke $(date)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
$PY src/eval/srqa_tts.py --srqa data/srqa_smoke --tasks smoke 2>&1 | filt
for spec in ckpt/smoke/final:smoke_cot base:smoke_base; do ck=${spec%%:*}; nm=${spec##*:}
  $PY src/eval/infer_moshi.py --ckpt $ck --name $nm --srqa data/srqa_smoke --tasks smoke --bs 4 --max_new 200 2>&1 | filt
  $PY src/eval/transcribe.py --name $nm --tasks smoke 2>&1 | filt
  cat results/$nm/smoke.jsonl results/$nm/smoke.hyp.jsonl
done
$PY src/eval/qwen2_audio.py --srqa data/srqa_smoke --tasks smoke 2>&1 | filt; cat results/qwen2_audio/smoke.hyp.jsonl
PYTHONPATH=$TWL/ext/flash_attn_shim:$TWL/ext/Kimi-Audio:$PYTHONPATH $E/twlkimi/bin/python src/eval/kimi_audio.py --srqa data/srqa_smoke --tasks smoke 2>&1 | filt
cat results/kimi_audio/smoke.hyp.jsonl
rm -rf ckpt/smoke/resume ckpt/smoke/resume.tmp
echo "== SMOKE PASSED $(date)"
