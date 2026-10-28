# UniEmbedder

# Protein Embeddings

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

Clone the repository:

    git clone https://github.com/gabryvzz/UniEmbedder.git
    cd UniEmbedder

Create and activate the Conda environment:

    conda env create -f environment.yml
    conda activate uembed_env

...

## Usage

See the command-line options:

    python run.py --help

    Example:
    python run.py --fasta <file.fa> --opath <output_emb_dir> --model_name <model_name> 

## Input

FASTA files
protein identifiers will be extracted from the fasta file

## Output

The output embeddings will be stored in the specified --opath <output_emb_dir> dir
Embeddings will be stored in .pt files with format:
    <protein_identifier>_<embedding_type>.pt
Example:
    P09211_pertok.pt

Embedding types supported:
    per-token embeddings (pertok): 
        actual output of the plms. They come in a form of (L,D) tensors, with:
            L: length of the proteins
            D: embedding dimensions; refers to the number of hidden states of the layer used for the extraction
    
    Average pooling embeddings (avgpool): 
        embedding vectors obtained avter average pooling of the per-token embeddings. They come in a form of (D,) tensors with D equals to the embedding dimensions

## Hardware requirements

...

## Citation

...

## License
...
