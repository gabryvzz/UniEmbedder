#!/usr/bin/env python
"""
Print a summary of an embeddings .h5 file: metadata and one line per stored protein
"""
import sys
import h5py

path = sys.argv[1]  # path of the .h5 file, given on the command line

with h5py.File(path, "r") as f:
    # File-level metadata written by run.py
    print("Metadata:")
    for k, v in f.attrs.items():
        print(f"  {k}: {v}")

    print(f"\nProteins stored: {len(f['pertok'])}\n")
    print(f"{'IDs':30s} {'shape':>12s} {'seq_len':>8s}  md5")
    for key, ds in f["pertok"].items():
        ids = ", ".join(ds.attrs["ids"])  # original FASTA IDs of this sequence
        print(f"{ids:30s} {str(ds.shape):>12s} {ds.attrs['seq_len']:>8d}  {key}")