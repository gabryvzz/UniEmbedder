# UniEmbedder

A Python pipeline for extracting protein sequence embeddings
using pretrained protein language models.

![UniEmbedder pipeline](docs/uniembedder_pipeline.png)

## Overview

This project provides tools to extract protein representations
from pretrained models and save them for downstream analysis.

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
python -m pip install transformers accelerate huggingface_hub pandas numpy tiktoken sentencepiece protobuf biopython h5py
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

    Example (HDF5 output, see Output):
    python run.py --fasta <file.fa> --opath <output_emb_dir> --model_name <model_name> --format h5

An interrupted h5 run leaves a `<name>.h5.tmp` file: rerun the same command with `--resume` to compute only the missing sequences.

Use the file:

    run.sh

as template for slurm runs (edit your_env name)

## Input

FASTA files

Protein identifiers will be extracted from the fasta file

## Output

The output embeddings will be stored in the specified --opath <output_emb_dir> dir

### HDF5 format (`--format h5`)

One file per run: `<output_emb_dir>/<model_name>/layer<L>/<fasta_name>.h5`

    pertok/<md5>   (L, D) per-token embeddings
    mean/<md5>     (D,)   average pooling embeddings
    file attributes: model, layer, dtype (float16 by default, see --dtype), fasta

Each protein is stored under the md5 of its sequence: identical sequences are stored once, and their protein identifiers are kept in the `ids` attribute.

Quick look at a file (metadata and one line per protein):

    python inspect_h5.py <file.h5>

Load embeddings in Python (`utils/embeddings.py`):

```python
from utils.embeddings import get_embedding, get_embeddings

emb_dir = "<output_emb_dir>/esm2_8m/layer-1"
x = get_embedding(emb_dir, "P09211")                    # (L, D) per-token
v = get_embedding(emb_dir, "P09211", kind="mean")       # (D,)
X = get_embeddings(emb_dir, ["P09211", "O14880"])       # (N, D) mean embeddings
```

`utils/embeddings.py` also provides `cosine_similarity`, `similarity_matrix` and `residue_similarity` to compare embeddings.

### PT format (`--format pt`, default)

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