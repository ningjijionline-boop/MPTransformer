"""
Masked Patch Transformer (MPTransformer) for sepsis onset prediction.

Implements the model described in "When Missing Data Predicts Sepsis:
Characterizing Sparsity-Driven Biases and an Imputation-Free Transformer for
ICU Time Series". The module follows the Time-Series-Library interface
(https://github.com/thuml/Time-Series-Library, MIT licence) so that
`Encoder`/`EncoderLayer` and the experiment scaffolding can be reused.
"""

import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbeddingMiss


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class Model(nn.Module):
    """
    Masked Patch Transformer.

    Learns exclusively from observed clinical values, without imputation:

    - normalization statistics are computed over observed entries only;
    - the observation window is segmented into non-overlapping 6 h patches,
      processed independently per variable;
    - patches whose missing rate exceeds an adaptive threshold are replaced by a
      learnable mask token and excluded from subsequent reasoning;
    - the per-patch missing rate enters self-attention as an additive bias;
    - patch representations are aggregated by global average pooling before the
      linear classification layer.
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Patches are non-overlapping and 6 h long, so stride equals patch length
        # and no padding is applied. A window of L hours yields L // 6 patches
        # (four patches for the 24 h window used throughout the paper).
        patch_len = 6
        stride = patch_len
        padding = 0

        num_patches = int((self.seq_len + padding - patch_len) / stride + 1)
        print(f"[MPTransformer] window={self.seq_len}h, patch_len={patch_len}, "
              f"stride={stride}, num_patches={num_patches}")

        # Patching and embedding
        self.patch_embedding = PatchEmbeddingMiss(
            configs.d_model, patch_len, stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
        )

        self.dropout = nn.Dropout(configs.dropout)
        # Input dimension is d_model * enc_in, independent of the number of
        # patches, because patches are averaged before the projection.
        self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)

        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MPTransformer] trainable parameters: {n_params:,}")

    def classification(self, x_enc, mask):
        """
        Args:
            x_enc: [B, L, C] input time series
            mask:  [B, L, C] missing indicator (1 = missing, 0 = observed)

        Returns:
            output: [B, num_class] classification logits
        """
        # Missing-aware normalization: statistics are computed over observed
        # entries only, so missing entries do not distort feature scaling.
        if mask is not None:
            observed_mask = (1 - mask).bool()
            means = (x_enc * (1 - mask)).sum(dim=1, keepdim=True) / (observed_mask.sum(dim=1, keepdim=True) + 1e-5)
            x_enc_centered = x_enc - means
            stdev = torch.sqrt(
                ((x_enc_centered ** 2) * (1 - mask)).sum(dim=1, keepdim=True) /
                (observed_mask.sum(dim=1, keepdim=True) + 1e-5) + 1e-5
            )
            x_enc = torch.where(observed_mask, x_enc_centered / stdev, x_enc)
        else:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        x_enc = x_enc.permute(0, 2, 1)  # [B, C, L]

        # The mask is passed through so the patch embedding can return per-patch
        # missing rates, which the encoder consumes as the attention bias.
        if mask is not None:
            mask = mask.permute(0, 2, 1)  # [B, C, L]
            enc_out, n_vars, patch_mask = self.patch_embedding(x_enc, mask)
        else:
            enc_out, n_vars = self.patch_embedding(x_enc)
            patch_mask = None

        enc_out, attns = self.encoder(enc_out, attn_mask=patch_mask)  # [B*C, num_patch, d_model]

        B = x_enc.shape[0]
        enc_out = enc_out.reshape(B, n_vars, -1, enc_out.shape[-1])
        output = enc_out.mean(dim=2)   # global average pooling over patches
        output = output.reshape(B, -1)

        output = self.dropout(output)
        output = self.projection(output)  # [B, num_class]

        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # The second positional argument carries the missing indicator.
        return self.classification(x_enc, x_mark_enc)
