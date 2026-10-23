#!/bin/bash

#SBATCH -J UniEmbedding_esm2_8M     # job name
#SBATCH -o job_%j.out               # std out
#SBATCH -e job_%j.err               # std err
#SBATCH --time=01:00:00             # time limit
#SBATCH --nodes=1                   # number of nodes
#SBATCH --gres=gpu:1                # gpus per node
#SBATCH --partition=long            # general purpose gpu partition
#SBATCH --qos=cscc-gpu-qos          # QoS
#SBATCH --mem=16G

# (Optional)
#SBATCH --cpus-per-task=4           # cpus core per gpu task

echo "=== Job launched on $(hostname) - $(date) ==="
echo "$(nvidia-smi)"

# Load necessary modules
module load rocm
module load mpi

# 1. Conda env activation
source ~/.bashrc
conda activate torch_env

# 2. Redirects on HF cache in scratch
export HF_HOME="/scratch/$USER/huggingface_cache"
mkdir -p "$HF_HOME"

# (For the future)
# export HF_TOKEN="<token>"

# 3. Creates log path
mkdir -p logs

# 4. Arguments
FASTA_FILE=$1
OUTPUT_DIR=$2
MODEL_NAME=$3

# 5. Script execution
python extract_embeddings.py \
    --fasta "$FASTA_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16

echo "=== Job COMPLETED - $(date) ==="