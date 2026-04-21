#!/bin/bash
#SBATCH --job-name=rlinf-model-dl
#SBATCH --partition=gpu
#SBATCH --account=cis250515-gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/anvil/scratch/x-kzhu7/FlowOPD/download_model_%j.log

# Download pi0.5 SFT pretrained model from HuggingFace
# Model: RLinf/RLinf-Pi05-LIBERO-SFT (LIBERO Spatial+Object+Goal+Long)

set -e

echo "===== Downloading π0.5 SFT Model ====="
echo "Node: $(hostname), Date: $(date)"

SCRATCH=/anvil/scratch/x-kzhu7
VENV_DIR=$SCRATCH/FlowOPD/rlinf-openpi-venv
MODEL_DIR=$SCRATCH/models

mkdir -p $MODEL_DIR $SCRATCH/tmp

# ---- SSL + HF mirror ----
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$SCRATCH/.cache/huggingface
export TMPDIR=$SCRATCH/tmp

# ---- Load modules ----
module load conda/2025.02
source $VENV_DIR/bin/activate
echo "Python: $(python --version)"
echo "HF_ENDPOINT: $HF_ENDPOINT"

# ---- Download π0.5 LIBERO SFT model ----
PI05_MODEL_DIR=$MODEL_DIR/RLinf-Pi05-LIBERO-SFT

if [ -f "$PI05_MODEL_DIR/config.json" ]; then
    echo "π0.5 model already exists at $PI05_MODEL_DIR, skipping."
else
    echo "Downloading RLinf/RLinf-Pi05-LIBERO-SFT (~6GB)..."
    python -c "
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['SSL_CERT_FILE'] = '/etc/ssl/certs/ca-bundle.crt'
os.environ['REQUESTS_CA_BUNDLE'] = '/etc/ssl/certs/ca-bundle.crt'
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='RLinf/RLinf-Pi05-LIBERO-SFT',
    local_dir='$PI05_MODEL_DIR',
    ignore_patterns=['*.bin'],  # prefer safetensors
)
print(f'Downloaded to: {path}')
"
fi

echo ""
ls -lh $PI05_MODEL_DIR/ 2>/dev/null | head -20

echo ""
echo "===== Download Complete at $(date) ====="
echo ""
echo "Model path: $PI05_MODEL_DIR"
echo ""
echo "Next: Submit training job"
echo "  sbatch /anvil/scratch/x-kzhu7/FlowOPD/train_pi05_libero.sh"
