#!/bin/bash
#SBATCH --job-name=twl_baselines
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
# Everything that does not depend on our training. Steps are independent: one failure does not stop the rest.
source /home/DLApplication/jun/twl/env.sh
cd $TWL
filt() { grep --line-buffered -v -i -E 'warn|INFO|it/s\]' || true; }
echo "[$SLURM_JOB_NAME $SLURM_JOB_ID] start $(date)"
FAIL=0
step() { echo "== $1 $(date)"; shift; "$@" 2>&1 | filt; rc=${PIPESTATUS[0]}; echo "== rc=$rc"; [ $rc -eq 0 ] || FAIL=1; }
step llama2 $PYV src/eval/text_llm.py --model NousResearch/Llama-2-7b-chat-hf --name llama2_7b_chat
step gemma  $PYV src/eval/text_llm.py --model unsloth/gemma-7b-it --name gemma_7b_it
step qwen2  $PY src/eval/qwen2_audio.py
step kimi   env PYTHONPATH=$TWL/ext/flash_attn_shim:$TWL/ext/Kimi-Audio:$PYTHONPATH $E/twlkimi/bin/python src/eval/kimi_audio.py
step moshi_base_infer $PY src/eval/infer_moshi.py --ckpt base --name moshi_base
step moshi_base_asr   $PY src/eval/transcribe.py --name moshi_base
echo "[$SLURM_JOB_NAME] end $(date) FAIL=$FAIL"
exit $FAIL
