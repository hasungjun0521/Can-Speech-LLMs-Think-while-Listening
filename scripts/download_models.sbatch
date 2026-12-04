#!/bin/bash
#SBATCH --job-name=twl_download
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
source /home/DLApplication/jun/twl/env.sh
$PY - <<'PY'
from huggingface_hub import snapshot_download
jobs = [
  ("hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4", None, None),
  ("NousResearch/Llama-2-7b-chat-hf", None, ["*.json", "*.safetensors", "tokenizer.model"]),
  ("unsloth/gemma-7b-it", None, None),
  ("Qwen/Qwen2-Audio-7B-Instruct", None, None),
  ("moonshotai/Kimi-Audio-7B-Instruct", None, None),
  ("openai/whisper-large-v3", None, ["*.json", "model.safetensors", "*.txt"]),
  ("fixie-ai/llama-questions", "dataset", None),
  ("hexgrad/Kokoro-82M", None, None),
]
for repo, rt, pat in jobs:
    p = snapshot_download(repo, repo_type=rt, allow_patterns=pat, max_workers=2)
    print("OK", repo, p, flush=True)
PY
