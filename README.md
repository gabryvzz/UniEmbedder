# UniEmbedder

A Python pipeline for extracting protein sequence embeddings
using pretrained protein language models.

## Overview

This project provides tools to extract protein representations
from pretrained models and save them for downstream analysis.

## Supported models

- ProtT5
- ESM2 (except ESM2_15B)
- ESMC

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/gabryvzz/UniEmbedder.git
cd UniEmbedder
```

### 2. Create and activate the Conda environment

```bash
conda create -n your_env python=3.10 -y
conda activate your_env
```

### 3. Install PyTorch

Choose **ONE** of the following options according to your system configuration.

NVIDIA GPU — CUDA 11.8

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

CPU only

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install the remaining dependencies


```bash
python -m pip install transformers accelerate huggingface_hub pandas numpy tiktoken sentencepiece protobuf biopython
```

### 5. Verify the installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

### 6. HuggingFace authentication (Optional)
Generate a HF token:
Log-in in HuggingFace → Settings → Access Tokens → Create a token with read permissions

Save your HF_TOKEN in a safe place

Run the Bash command (you need to do it every time)
```bash
export HF_TOKEN="<your_token>"
```

Or modify the run.sh file accordingly

## Usage

See the command-line options:

    python run.py --help

    Example:
    python run.py --fasta <file.fa> --opath <output_emb_dir> --model_name <model_name> 

Use the file:

    run.sh

as template for slurm runs (edit your_env name)

## Input

FASTA files

Protein identifiers will be extracted from the fasta file

## Output

The output embeddings will be stored in the specified --opath <output_emb_dir> dir
Embeddings will be stored in .pt files with format:

    <protein_identifier>_<embedding_type>.pt

Example:

    P09211_pertok.pt

Embedding types supported:

    Per-token embeddings (pertok): 

        Actual output of the plms. They come in a form of (L,D) tensors, with:

            L: length of the proteins
            D: embedding dimensions; refers to the number of 
            hidden states of the layer used for the extraction
    
    Average pooling embeddings (avgpool): 

        Embedding vectors obtained after average pooling of the per-token embeddings. 
        They come in a form of (D,) tensors with D equals to the embedding dimensions
