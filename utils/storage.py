#!/usr/bin/env python
"""Write and read PLM embeddings stored in HDF5 files, keyed by sequence hash.

File layout:
    pertok/<md5>   (L, D) per-residue embedding
    avgpool/<md5>     (D,)   avgpool over residues
    file attrs:    run metadata (model, layer, dtype, ...)
    pertok/<md5> attrs: ids (original protein IDs), seq_len (true sequence length)
"""

import glob
import hashlib
import os

import h5py
import numpy as np

# Metadata that must match across shards read together
CONSISTENCY_KEYS = ("model", "layer", "dtype")


def seq_key(seq: str) -> str:
    """Unique key of a sequence: md5 of the upper-case sequence."""
    return hashlib.md5(str(seq).upper().encode()).hexdigest()


class H5Writer:
    """Writes embeddings to <path>.tmp and renames it to <path> only on close (atomic write)."""

    def __init__(self, path: str, metadata: dict, dtype: str = "float16", resume: bool = False):
        self.path = path
        self.tmp = path + ".tmp"
        self.dtype = np.dtype(dtype)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        if not resume and os.path.exists(self.tmp):
            os.remove(self.tmp)  # leftover of an interrupted run: start from scratch
        if resume and os.path.exists(path) and not os.path.exists(self.tmp):
            os.replace(path, self.tmp)  # extend a completed file
        # resume with an existing .tmp: continue the interrupted run

        self.h5 = h5py.File(self.tmp, "a")  # "a": read/write, create if missing
        self.h5.attrs.update({k: str(v) for k, v in metadata.items()})
        self.h5.attrs["dtype"] = self.dtype.name

    def has(self, key: str) -> bool:
        """True if this sequence is already stored."""
        return f"pertok/{key}" in self.h5

    def add_id(self, key: str, protein_id: str) -> None:
        """Attach another protein ID to an already stored sequence (no recomputation)."""
        ds = self.h5[f"pertok/{key}"]
        ids = list(ds.attrs.get("ids", []))
        if protein_id not in ids:
            ds.attrs["ids"] = ids + [protein_id]

    def write(self, key: str, protein_id: str, emb_pertok: np.ndarray, seq_len: int) -> None:
        """Store the per-residue embedding and its avgpool for one sequence."""
        emb = np.asarray(emb_pertok, dtype=np.float32)
        emb_cast = emb.astype(self.dtype)
        if not np.isfinite(emb_cast).all():  # e.g. values above the float16 max (~65504)
            raise ValueError(f"{protein_id}: non-finite values after casting to {self.dtype}; use --dtype float32")

        ds = self.h5.create_dataset(f"pertok/{key}", data=emb_cast)
        ds.attrs["ids"] = [protein_id]
        ds.attrs["seq_len"] = seq_len  # if emb.shape[0] != seq_len the model truncated the sequence
        # avgpool computed in float32, then cast: more accurate than averaging float16 values
        self.h5.create_dataset(f"avgpool/{key}", data=emb.mean(axis=0).astype(self.dtype))

    def close(self) -> None:
        """Close the file and publish it under its final name."""
        self.h5.close()
        os.replace(self.tmp, self.path)  # atomic on the same filesystem


class EmbeddingStore:
    """Read-only access to all .h5 shards in one directory (same model and layer)."""

    def __init__(self, directory: str, pattern: str = "*.h5"):
        self.files = sorted(glob.glob(os.path.join(directory, pattern)))  # .h5.tmp files are not matched
        if not self.files:
            raise FileNotFoundError(f"No {pattern} files in {directory}")
        self._h5 = [h5py.File(f, "r") for f in self.files]
        self.metadata = dict(self._h5[0].attrs)
        self._check_consistency()

        # Index: sequence key -> open file that contains it (first shard wins on duplicates)
        self._index = {}
        for h5 in self._h5:
            for key in h5["pertok"].keys():
                self._index.setdefault(key, h5)

    def _check_consistency(self) -> None:
        """Refuse to mix shards from different models, layers or dtypes."""
        for f, h5 in zip(self.files[1:], self._h5[1:]):
            for k in CONSISTENCY_KEYS:
                if str(h5.attrs.get(k)) != str(self.metadata.get(k)):
                    raise ValueError(f"{f}: '{k}' = {h5.attrs.get(k)} differs from {self.files[0]} ({self.metadata.get(k)})")

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, seq: str) -> bool:
        return seq_key(seq) in self._index

    def get(self, seq: str, kind: str = "pertok") -> np.ndarray:
        """Return one embedding as float32: kind='pertok' -> (L, D), kind='avgpool' -> (D,)."""
        key = seq_key(seq)
        if key not in self._index:
            raise KeyError(f"Sequence not found (md5 {key})")
        # [()] reads the whole dataset from disk into a numpy array
        return self._index[key][f"{kind}/{key}"][()].astype(np.float32)

    def get_many(self, seqs, kind: str = "avgpool") -> np.ndarray:
        """Stack avgpool embeddings into an (N, D) matrix; for 'pertok' loop over get() (lengths differ)."""
        if kind != "avgpool":
            raise ValueError("get_many only supports kind='avgpool'")
        return np.stack([self.get(s, "avgpool") for s in seqs])

    def close(self) -> None:
        for h5 in self._h5:
            h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()