# UniEmbedder

A Python pipeline for extracting protein sequence embeddings
using pretrained protein language models.

## Overview

This project provides tools to extract protein representations
from pretrained models and save them for downstream analysis.

## Supported models

```mermaid
flowchart LR
    subgraph T5["Rostlab · ProtT5"]
        prott5["<b>prott5</b><br/>3B params · D = 1024 · 24 layers"]
    end

    subgraph ESM2["Meta AI · ESM2"]
        esm2_8m["<b>esm2_8m</b><br/>8M params · D = 320 · 6 layers"]
        esm2_650m["<b>esm2_650m</b><br/>650M params · D = 1280 · 33 layers"]
        esm2_3b["<b>esm2_3b</b><br/>3B params · D = 2560 · 36 layers"]
        esm2_15b["<b>esm2_15b</b><br/>15B params · D = 5120 · 48 layers<br/><i>not supported yet</i>"]
    end

    subgraph ESMC["ESM C · Cambrian"]
        esmc_300m["<b>esmc_300m</b><br/>300M params · D = 960 · 30 layers"]
        esmc_600m["<b>esmc_600m</b><br/>600M params · D = 1152 · 36 layers"]
        esmc_6b["<b>esmc_6b</b><br/>6B params · D = 2560 · 80 layers"]
    end

    IN["FASTA file"] --> RUN["run.py<br/>--model_name"]
    RUN --> T5
    RUN --> ESM2
    RUN --> ESMC
    T5 --> OUT
    ESM2 --> OUT
    ESMC --> OUT
    OUT["Embeddings (.pt)<br/>pertok: (L, D)<br/>avgpool: (D,)"]

    classDef wip stroke-dasharray: 5 5,color:#888
    class esm2_15b wip
```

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

        Original output of the plms. They come in a form of (L,D) tensors, with:

        L: length of the proteins
        D: embedding dimensions; refers to the number of  hidden states of the layer used for the extraction
    
    Average pooling embeddings (avgpool): 

        Embedding vectors obtained after average pooling of the per-token embeddings. 
        They come in a form of (D,) tensors with D equals to the embedding dimensions
