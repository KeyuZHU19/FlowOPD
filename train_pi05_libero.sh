#!/bin/bash
#SBATCH --job-name=pi05-ppo
#SBATCH --partition=gpu
#SBATCH --account=cis250515-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=/anvil/scratch/x-kzhu7/FlowOPD/train_pi05_%j.log

# Train π0.5 on LIBERO-Spatial with PPO (ReinFlow / flow_noise mechanism)

set -e

echo "===== π0.5 PPO Training on LIBERO-Spatial ====="
echo "Node: $(hostname), GPUs: $(nvidia-smi -L 2>/dev/null | wc -l)"
echo "Date: $(date)"

SCRATCH=/anvil/scratch/x-kzhu7
RLINF_DIR=$SCRATCH/FlowOPD/RLinf
VENV_DIR=$SCRATCH/FlowOPD/rlinf-openpi-venv
MODEL_DIR=$SCRATCH/models/RLinf-Pi05-LIBERO-SFT
RESULTS_DIR=$SCRATCH/FlowOPD/results

mkdir -p $RESULTS_DIR $SCRATCH/tmp

# ---- Redirect caches ----
export UV_CACHE_DIR=$SCRATCH/.cache/uv
export HF_HOME=$SCRATCH/.cache/huggingface
export TMPDIR=$SCRATCH/tmp
export MS_ASSET_DIR=$SCRATCH/.maniskill
export TOKENIZER_DIR=$SCRATCH/.cache/openpi

# ---- SSL + HF mirror ----
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export HF_ENDPOINT=https://hf-mirror.com

# ---- GPU rendering ----
export NVIDIA_DRIVER_CAPABILITIES=all
export PYOPENGL_PLATFORM=osmesa   # use osmesa on HPC (no display)
export MUJOCO_GL=osmesa

# ---- Load modules ----
module load modtree/gpu
module load cuda/12.8.0
module load cudnn/cuda-12.8_9.17
module load conda/2025.02

# ---- Activate venv ----
source $VENV_DIR/bin/activate
echo "Python: $(python --version)"
echo "Torch: $(python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())')"

# ---- Verify model exists ----
if [ ! -f "$MODEL_DIR/config.json" ]; then
    echo "ERROR: Model not found at $MODEL_DIR"
    echo "Please run: sbatch /anvil/scratch/x-kzhu7/FlowOPD/download_model.sh first"
    exit 1
fi
echo "Model: $MODEL_DIR"

# ---- Run training ----
cd $RLINF_DIR

# Set required env vars (same as run_embodiment.sh)
export EMBODIED_PATH="${RLINF_DIR}/examples/embodiment"
export REPO_PATH=$RLINF_DIR
export ROBOT_PLATFORM="LIBERO"
export MUJOCO_GL="osmesa"         # osmesa for headless HPC (no EGL / X11)
export PYOPENGL_PLATFORM="osmesa"
export PYTHONPATH=${REPO_PATH}:$PYTHONPATH

CONFIG_NAME="libero_spatial_ppo_openpi_pi05"
SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"
LOG_DIR="${RESULTS_DIR}/$(date +'%Y%m%d-%H%M%S')-${CONFIG_NAME}"
mkdir -p "$LOG_DIR"

echo "Config: $CONFIG_NAME"
echo "Log dir: $LOG_DIR"

# Using the pi0.5 PPO config with flow_noise (ReinFlow mechanism)
# Override model paths and results dir via Hydra overrides
python ${SRC_FILE} \
    --config-path ${EMBODIED_PATH}/config/ \
    --config-name ${CONFIG_NAME} \
    "actor.model.model_path=$MODEL_DIR" \
    "rollout.model.model_path=$MODEL_DIR" \
    "runner.logger.log_path=$LOG_DIR" \
    "actor.model.openpi.noise_method=flow_noise" \
    "actor.model.openpi.joint_logprob=True" \
    "algorithm.entropy_bonus=0.005" \
    "env.train.total_num_envs=32" \
    "algorithm.rollout_epoch=2" \
    "actor.micro_batch_size=64" \
    "actor.global_batch_size=256" \
    "actor.enable_offload=True" \
    "rollout.enable_offload=True" \
    2>&1 | tee -a "${LOG_DIR}/run.log"

echo "===== Training finished at $(date) ====="
