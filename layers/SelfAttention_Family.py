"""
Missing-aware self-attention for MPTransformer.

`FullAttention` adds the per-patch missing rate to the attention score as an
additive bias with a learnable coefficient, one per encoder layer.

Follows the Time-Series-Library layer interface
(https://github.com/thuml/Time-Series-Library, MIT licence).
"""

import math

import numpy as np
import torch
import torch.nn as nn

from utils.masking import TriangularCausalMask


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

        # Learnable missing-rate penalty coefficient, one per encoder layer.
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        """
        Args:
            queries, keys, values: [B, L, H, E]
            attn_mask: either
                1. a [B, L] float tensor of per-patch missing rates in [0, 1], or
                2. a TriangularCausalMask object (causal-attention path), or
                3. None.

        Implements Score(i, j) = (Q_i . K_j^T) / sqrt(d) - alpha * r_j, where r_j
        is the missing rate of key patch j and alpha is a learnable scalar, one
        per encoder layer, initialised to 1.0.
        """
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / math.sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        # The dot product is scaled first, so the penalty enters the score at
        # unit weight: Score(i, j) = (Q_i . K_j^T) / sqrt(d) - alpha * r_j.
        scores = scores * scale

        # Per-patch missing rate applied as an additive attention bias.
        if attn_mask is not None and isinstance(attn_mask, torch.Tensor):
            if attn_mask.dtype == torch.float:
                # [B, 1, 1, S], indexed by the key patch j, so the penalty varies
                # along the softmax dimension and down-weights missing-heavy keys.
                missing_bias = attn_mask[:, None, None, :]
                scores = scores - self.alpha * missing_bias
                # Consumed here, so the causal-mask branch below is skipped.
                attn_mask = None

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        # attn_mask is forwarded unchanged; FullAttention dispatches on its type,
        # which may be None, a float tensor of missing rates, or a causal mask.
        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )

        out = out.view(B, L, -1)

        return self.out_projection(out), attn
