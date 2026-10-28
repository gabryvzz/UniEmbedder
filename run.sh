#!/bin/bash


#SBATCH -J "UniEmbedding"
#SBATCH -o job_%j.out
#SBATCH -e job_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=gpu-debug-qos
#SBATCH --mem=16G

# (Optional)
#SBATCH --cpus-per-task=4           # cpus core per gpu task

# hardware control
echo "=== GPU state ==="
if command -v rocm-smi &> /dev/null; then
    rocm-smi
elif command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "No GPU tool found"
fi
echo "======================="
echo "=== Job launched on $(hostname) - $(date) ==="
echo "$(nvidia-smi)"

# Load necessary modules
module load rocm
module load mpi

# 1. Conda env activation
source ~/.bashrc
# change "your_env" with the name of your environment @@@
conda activate your_env

# 2. Redirects on HF cache in lustre storage
export HF_HOME="/l/users/$USER/huggingface_cache"
mkdir -p "$HF_HOME"

# Place here your HuggingFace token and uncomment
# export HF_TOKEN="<token>"

# 3. Arguments (feel free to modify)
FASTA_FILE=$1
OUTPUT_DIR=$2
MODEL_NAME=$3
LAYER=$4

# 4. Script execution
python run.py \
    --fasta "$FASTA_FILE" \
    --opath "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16

echo "=== Job COMPLETED - $(date) ==="