#!/bin/bash
#SBATCH --job-name=rlinf-assets
#SBATCH --partition=gpu
#SBATCH --account=cis250515-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/anvil/scratch/x-kzhu7/FlowOPD/download_assets_%j.log

set -e

echo "===== Downloading RLinf Assets ====="
echo "Node: $(hostname), Date: $(date)"

SCRATCH=/anvil/scratch/x-kzhu7
RLINF_DIR=$SCRATCH/FlowOPD/RLinf
VENV_DIR=$SCRATCH/FlowOPD/rlinf-openpi-venv

# ---- Redirect caches to scratch ----
mkdir -p $SCRATCH/.cache/uv $SCRATCH/.cache/pip $SCRATCH/tmp $SCRATCH/.maniskill

export UV_CACHE_DIR=$SCRATCH/.cache/uv
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export HF_HOME=$SCRATCH/.cache/huggingface
export TMPDIR=$SCRATCH/tmp

# ---- SSL fix for uv-installed Python ----
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt

# ---- HuggingFace mirror ----
export HF_ENDPOINT=https://hf-mirror.com

# ---- ManiSkill asset dir on scratch (not home) ----
export MS_ASSET_DIR=$SCRATCH/.maniskill
export DOWNLOAD_DIR=$SCRATCH

# ---- Load modules ----
module load modtree/gpu
module load cuda/12.8.0
module load conda/2025.02

# ---- Activate venv ----
source $VENV_DIR/bin/activate
echo "Python: $(python --version)"
echo "HF_ENDPOINT: $HF_ENDPOINT"
echo "MS_ASSET_DIR: $MS_ASSET_DIR"

# ---- Download ManiSkill assets ----
echo ""
echo "--- Downloading ManiSkill assets (bridge_v2_real2sim, widowx250s) ---"
mkdir -p $MS_ASSET_DIR

python -c "
import ssl, certifi, urllib.request
# Override SSL context to use certifi certs
ssl._create_default_https_context = ssl.create_default_context
print('SSL context OK, certifi path:', certifi.where() if __import__('importlib').util.find_spec('certifi') else 'not installed')
" 2>/dev/null || true

# Download with SSL cert fix
python -c "
import os, ssl
# Try system certs first, then fall back to no verification
cert_file = '/etc/ssl/certs/ca-bundle.crt'
if os.path.exists(cert_file):
    os.environ['SSL_CERT_FILE'] = cert_file
    os.environ['REQUESTS_CA_BUNDLE'] = cert_file
    print(f'Using cert: {cert_file}')

import mani_skill.utils.download_asset as da
import sys
sys.argv = ['download_asset', 'bridge_v2_real2sim', '-y']
try:
    da.main(da.parse_args())
except SystemExit:
    pass
" || {
    echo "SSL cert fix failed, trying with SSL verification disabled..."
    PYTHONHTTPSVERIFY=0 python -m mani_skill.utils.download_asset bridge_v2_real2sim -y || \
    echo "WARNING: bridge_v2_real2sim download failed - will skip (not needed for LIBERO-only training)"
}

PYTHONHTTPSVERIFY=0 python -m mani_skill.utils.download_asset widowx250s -y || \
    echo "WARNING: widowx250s download failed - will skip (not needed for LIBERO-only training)"

# ---- Download OpenPI tokenizer ----
echo ""
echo "--- Downloading OpenPI tokenizer ---"
TOKENIZER_DIR=$SCRATCH/.cache/openpi
mkdir -p $TOKENIZER_DIR

if [ -f "$TOKENIZER_DIR/paligemma_tokenizer.model" ]; then
    echo "Tokenizer already exists, skipping."
else
    # Use huggingface-hub with mirror
    python -c "
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ.setdefault('SSL_CERT_FILE', '/etc/ssl/certs/ca-bundle.crt')
from huggingface_hub import snapshot_download
snapshot_download('RLinf/openpi_tokenizer', local_dir='$TOKENIZER_DIR')
print('Tokenizer downloaded to $TOKENIZER_DIR')
" || echo "WARNING: Tokenizer download failed, will retry manually"
fi

# ---- Set asset paths in venv activate script ----
echo "" >> $VENV_DIR/bin/activate
echo "# RLinf asset paths" >> $VENV_DIR/bin/activate
echo "export MS_ASSET_DIR=$MS_ASSET_DIR" >> $VENV_DIR/bin/activate
echo "export TOKENIZER_DIR=$TOKENIZER_DIR" >> $VENV_DIR/bin/activate
echo "export HF_ENDPOINT=https://hf-mirror.com" >> $VENV_DIR/bin/activate
echo "export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt" >> $VENV_DIR/bin/activate
echo "export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt" >> $VENV_DIR/bin/activate

# ---- Sanity check ----
echo ""
echo "--- Sanity check ---"
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import openpi; print('openpi: OK')"
python -c "import mani_skill; print('mani_skill: OK')"
python -c "import libero; print('libero: OK')"

echo ""
echo "===== Assets Download Complete at $(date) ====="
echo ""
echo "Next steps:"
echo "  source $VENV_DIR/bin/activate"
echo "  cd $RLINF_DIR"
echo "  bash examples/embodiment/run_embodiment.sh libero_spatial_ppo_openpi_quickstart"
