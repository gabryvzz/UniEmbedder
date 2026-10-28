#!/usr/bin/env python

'''
Stores functions for pooling techniques
'''

import torch

def validate_2d_emb(emb: torch.Tensor) -> torch.Tensor:
    '''Checks whether the embedding is a 2D size embedding'''
    if emb.ndim != 2:
        raise ValueError(
            f"Expected a 2D tensor (n_residues, embedding_dim), "
            f"Got shape {tuple(emb.shape)}"
        )

    if emb.shape[0] == 0:
        raise ValueError("Cannot compute average pooling of an empty sequence.")

    return emb

def avg_pooling(emb_pertok: torch.Tensor) -> torch.Tensor:
    '''Computes the Avrage Pool embeddings'''
    emb_pertok = validate_2d_emb(emb_pertok)   # Security check
    return torch.mean(emb_pertok, dim=0).detach().cpu().to(torch.float32).contiguous()
