# source this file
export E=/home/sungjunha/qwen/Social_data/Social_model/.sungjunha_envs
export PY=$E/twl/bin/python
export PYV=$E/twlvllm/bin/python
export HF_HUB_CACHE=/data/sungjunha/Social_data/Social_model/.sungjunha_cache/huggingface/hub
export HF_DATASETS_CACHE=/data/sungjunha/Social_data/Social_model/.sungjunha_cache/huggingface/datasets
export TWL=/home/DLApplication/jun/twl
export PYTHONPATH=$TWL/src
export LLAMA31_8B=$(ls -d /home/sungjunha/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
export MOSHI_REPO=kyutai/moshiko-pytorch-bf16
# Jobs go through SLURM (sbatch); SLURM sets CUDA_VISIBLE_DEVICES. Project limit: <= 2 GPUs total.
# Keep CPU/RAM usage minimal (user instruction).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export TOKENIZERS_PARALLELISM=false
