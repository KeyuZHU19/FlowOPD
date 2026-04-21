#!/bin/bash
#SBATCH --job-name=rlinf-install
#SBATCH --partition=gpu
#SBATCH --account=cis250515-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/anvil/scratch/x-kzhu7/FlowOPD/install_rlinf_%j.log

set -e

echo "===== Starting RLinf Installation ====="
echo "Node: $(hostname)"
echo "Date: $(date)"

# ---- Redirect all caches to scratch (home quota is limited) ----
SCRATCH=/anvil/scratch/x-kzhu7
mkdir -p $SCRATCH/.cache/uv $SCRATCH/.cache/pip $SCRATCH/.local/share $SCRATCH/tmp

# Move uv Python installs from home to scratch (if not already done)
if [ -d /home/x-kzhu7/.local/share/uv ] && [ ! -L /home/x-kzhu7/.local/share/uv ]; then
    echo "Moving ~/.local/share/uv to scratch..."
    cp -r /home/x-kzhu7/.local/share/uv $SCRATCH/.local/share/uv || true
    rm -rf /home/x-kzhu7/.local/share/uv
    ln -sfn $SCRATCH/.local/share/uv /home/x-kzhu7/.local/share/uv
    echo "Symlinked ~/.local/share/uv -> $SCRATCH/.local/share/uv"
else
    mkdir -p $SCRATCH/.local/share/uv
    ln -sfn $SCRATCH/.local/share/uv /home/x-kzhu7/.local/share/uv 2>/dev/null || true
fi

export UV_CACHE_DIR=$SCRATCH/.cache/uv
export UV_PYTHON_INSTALL_DIR=$SCRATCH/.local/share/uv/python
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export HF_HOME=$SCRATCH/.cache/huggingface
export TMPDIR=$SCRATCH/tmp
mkdir -p $TMPDIR

# SSL fix: uv-installed Python doesn't bundle system CA certs on HPC
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
# Also set HF mirror at job level (for ManiSkill asset downloads)
export HF_ENDPOINT=https://hf-mirror.com
export MS_ASSET_DIR=$SCRATCH/.maniskill

echo "UV_CACHE_DIR: $UV_CACHE_DIR"
echo "TMPDIR: $TMPDIR"
echo "SSL_CERT_FILE: $SSL_CERT_FILE"
echo "HF_ENDPOINT: $HF_ENDPOINT"

# ---- Load modules ----
module load modtree/gpu
module load cuda/12.8.0    # A100 + CUDA 12.8, compatible with RLinf
module load cudnn/cuda-12.8_9.17
module load conda/2025.02

echo "CUDA: $(nvcc --version 2>/dev/null | grep release || echo 'nvcc not found')"
echo "Python: $(python --version)"

# ---- Paths ----
WORK_DIR=/anvil/scratch/x-kzhu7/FlowOPD
RLINF_DIR=$WORK_DIR/RLinf
VENV_DIR=$WORK_DIR/rlinf-openpi-venv

echo "Working dir: $RLINF_DIR"
echo "Venv dir:    $VENV_DIR"

# ---- Set CUDA paths (needed for torch detection in flash-attn installer) ----
export CUDA_HOME=$CUDA_ROOT
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ---- Run RLinf install script ----
cd $RLINF_DIR

bash requirements/install.sh embodied \
    --model openpi \
    --env maniskill_libero \
    --venv $VENV_DIR \
    --no-root \
    --use-mirror

echo ""
echo "===== Installation Complete ====="
echo "Activate venv with:"
echo "  source $VENV_DIR/bin/activate"
echo ""

# ---- Quick sanity check ----
source $VENV_DIR/bin/activate
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import openpi; print('openpi imported OK')"
python -c "import rlinf; print('rlinf imported OK')" 2>/dev/null || echo "(rlinf not installed as package - normal without --install-rlinf)"

echo "===== Done at $(date) ====="
