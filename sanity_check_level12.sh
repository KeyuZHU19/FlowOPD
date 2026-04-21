#!/bin/bash
#SBATCH --job-name=pathkl_sanity
#SBATCH --partition=gpu
#SBATCH --account=cis250515-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --output=/anvil/scratch/x-kzhu7/FlowOPD/logs/pathkl_sanity_%j.out
#SBATCH --error=/anvil/scratch/x-kzhu7/FlowOPD/logs/pathkl_sanity_%j.err

set -e

module load cuda/12.8.0
module load cudnn/cuda-12.8_9.17

export HF_HOME=/anvil/scratch/x-kzhu7/huggingface
export UV_CACHE_DIR=/anvil/scratch/x-kzhu7/uv_cache
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=https://hf-mirror.com

MODEL_PATH=/anvil/scratch/x-kzhu7/models/RLinf-Pi05-LIBERO-SFT

cd /anvil/scratch/x-kzhu7/FlowOPD/RLinf
source ../rlinf-openpi-venv/bin/activate

echo "========================================="
echo "Level 1: real weights, same ckpt as teacher"
echo "========================================="
python scripts/sanity_check_path_kl.py --level 1 --model-path "$MODEL_PATH" --device cuda

echo "========================================="
echo "Level 2: perturbation sweep + gradient check"
echo "========================================="
python scripts/sanity_check_path_kl.py --level 2 --model-path "$MODEL_PATH" --device cuda

echo "All done."
