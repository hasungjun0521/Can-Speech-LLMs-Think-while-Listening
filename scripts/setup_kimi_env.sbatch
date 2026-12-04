#!/bin/bash
#SBATCH --job-name=twl_kimienv
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=/home/DLApplication/jun/twl/logs/slurm_%x_%j.out
set -e
source /home/DLApplication/jun/twl/env.sh
conda create -y -q -n twlkimi --override-channels -c conda-forge python=3.10 sox
K=$E/twlkimi/bin
$K/pip install -q torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$K/pip install -q -r $TWL/ext/kimi_requirements.txt
$K/pip install -q "transformers==4.51.3"
$K/python -c "import torch, transformers; print('KIMI ENV OK', torch.__version__, transformers.__version__)"
