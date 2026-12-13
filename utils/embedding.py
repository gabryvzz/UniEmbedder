#!/usr/bin/env python
"""
Helpers to inspect, extract and compare embeddings saved by run.py (--format h5).

Sections:
    1. Inspection     -> summarize_h5()
    2. Extraction     -> get_embedding(), get_embeddings()
    3. Comparison     -> cosine_similarity(), similarity_matrix(), residue_similarity()

Command line (summary of one file):
    python -m utils.embeddings <file.h5>
"""

import sys

import h5py
import numpy as np

from utils.storage import EmbeddingStore


# =====================================================================
# 1. Inspection
# =====================================================================

def summarize_h5(path: str, max_rows: int = 50) -> None:
    """Print the metadata of one .h5 file and one line per stored protein (IDs, shape, true length)."""
    with h5py.File(path, "r") as f:
        print("Metadata:")
        for k, v in f.attrs.items():
            print(f"  {k}: {v}")

        n = len(f["pertok"])
        print(f"\nProteins stored: {n}\n")
        print(f"{'IDs':30s} {'shape':>12s} {'seq_len':>8s}  md5")
        for i, (key, ds) in enumerate(f["pertok"].items()):
            if i == max_rows:
                print(f"... ({n - max_rows} more)")
                break
            ids = ", ".join(ds.attrs["ids"])             # original FASTA IDs of this sequence
            flag = "" if ds.shape[0] == ds.attrs["seq_len"] else "  <-- length mismatch"
            print(f"{ids:30s} {str(ds.shape):>12s} {ds.attrs['seq_len']:>8d}  {key}{flag}")


# =====================================================================
# 2. Extraction
# =====================================================================

def get_embedding(emb_dir: str, protein_id: str, kind: str = "pertok") -> np.ndarray:
    """Load one embedding by protein ID. Opens and closes the files: fine for a few lookups,
    for many lookups open one EmbeddingStore and call store.get_by_id() instead."""
    with EmbeddingStore(emb_dir) as store:
        return store.get_by_id(protein_id, kind)


def get_embeddings(emb_dir: str, protein_ids, kind: str = "mean"):
    """Load several embeddings by protein ID.
    kind='mean'   -> (N, D) numpy matrix, rows in the order of protein_ids
    kind='pertok' -> dict {protein_id: (L, D) array} (lengths differ, so no single matrix)"""
    with EmbeddingStore(emb_dir) as store:
        if kind == "mean":
            return np.stack([store.get_by_id(p, "mean") for p in protein_ids])
        return {p: store.get_by_id(p, "pertok") for p in protein_ids}


# =====================================================================
# 3. Comparison
# =====================================================================

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (e.g. two mean embeddings): 1 = same direction, 0 = orthogonal."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between the rows of X (N, D) -> (N, N).
    Use it with get_embeddings(..., kind='mean') to compare many proteins at once."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)   # normalize every row to length 1
    return Xn @ Xn.T


def residue_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity between every residue of protein A (La, D) and every residue of B (Lb, D)
    -> (La, Lb). High values along a diagonal suggest aligned regions."""
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    return An @ Bn.T


# Allows: python -m utils.embeddings <file.h5>   (run from the UniEmbedder folder)
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m utils.embeddings <file.h5>")
    summarize_h5(sys.argv[1])