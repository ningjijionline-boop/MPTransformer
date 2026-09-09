"""
Patch embedding for MPTransformer.

`PatchEmbeddingMiss` performs the patch projection, computes the per-patch
missing rate, applies the adaptive threshold tau, and substitutes a learnable
mask token for patches dominated by missing values.

Follows the Time-Series-Library layer interface
(https://github.com/thuml/Time-Series-Library, MIT licence).
"""

import math

import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class PatchEmbeddingMiss(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbeddingMiss, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Input encoding: projection of each patch onto a d_model-dim space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

        # Learnable mask token, shared across all variables, substituted for
        # patches whose missing rate exceeds the adaptive threshold tau.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, mean=0, std=0.02)

    def forward(self, x, mask=None):
        """
        Args:
            x:    [B, C, L] input time series
            mask: [B, C, L] missing indicator (1 = missing, 0 = observed), optional

        Returns:
            x:                  [B*C, patch_num, d_model] patch embeddings
            n_vars:             number of variables C
            patch_missing_rate: [B*C, patch_num] per-patch missing rate in [0, 1],
                                consumed downstream as the attention bias
        """
        n_vars = x.shape[1]

        x = self.padding_patch_layer(x)
        if mask is not None:
            mask = self.padding_patch_layer(mask)

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        if mask is not None:
            mask_patches = mask.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            patch_missing_rate = mask_patches.mean(dim=-1)
        else:
            patch_missing_rate = None

        B, C, patch_num, patch_len = x.shape
        x = x.reshape(B * C, patch_num, patch_len)

        if patch_missing_rate is not None:
            patch_missing_rate = patch_missing_rate.reshape(B * C, patch_num)

        x = self.value_embedding(x)

        # Adaptive threshold tau = clip(mean missing rate + 0.1, 0.80, 0.95),
        # recomputed at every forward pass over the patches of the current batch.
        if patch_missing_rate is not None:
            global_missing_rate = patch_missing_rate.mean()
            threshold = max(0.8, min(0.95, global_missing_rate + 0.1))
            high_missing_mask = (patch_missing_rate > threshold).unsqueeze(-1)
            mask_token_expanded = self.mask_token.expand(x.size(0), x.size(1), -1)
            # Substitution happens in embedding space, after the patch projection
            # and before the positional encoding is added.
            x = torch.where(high_missing_mask, mask_token_expanded, x)

        x = x + self.position_embedding(x)
        x = self.dropout(x)

        if patch_missing_rate is not None:
            return x, n_vars, patch_missing_rate
        return x, n_vars
