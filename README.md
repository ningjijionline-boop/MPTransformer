# MPTransformer

Part of the code for the paper

> *When Missing Data Predicts Sepsis: Characterizing Sparsity-Driven Biases and an
> Imputation-Free Transformer for ICU Time Series.*

This release contains the modules that implement the Masked Patch Transformer: the
missing-aware normalization, patching and mask-token substitution, the missing-aware
attention bias, and the training and evaluation loop.

## Files

| File | Contents |
| --- | --- |
| `models/MPTransformer.py` | The model. Missing-aware normalization, encoder, classification head. |
| `layers/Embed.py` | `PatchEmbeddingMiss`: patch projection, per-patch missing rate, adaptive threshold τ, learnable mask token. |
| `layers/SelfAttention_Family.py` | `FullAttention` with the missing-aware attention bias and its learnable per-layer coefficient α. |
| `exp/exp_classification.py` | Training loop, window-level and patient-level evaluation, SHAP attribution. |

The code follows the directory layout and module interfaces of
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) (MIT licence).
The following modules are imported by the files above and come from that framework
unchanged, so they are not duplicated here: `data_provider/data_factory.py` and its
dataset classes, `exp/exp_basic.py`, `utils/tools.py`, `utils/masking.py`, and
`layers/Transformer_EncDec.py`. Placing the files above at the corresponding paths of
a Time-Series-Library checkout, and registering `MPTransformer` in the model
dictionary of `exp/exp_basic.py`, gives a runnable setup.

## Method as implemented

- The 24 h observation window is segmented into **non-overlapping 6 h patches**
  (`patch_len = stride = 6`, no padding), processed independently per variable, giving
  four patches per window.
- Normalization statistics are computed over observed entries only.
- Patches whose missing rate exceeds `τ = clip(r̄ + 0.1, 0.80, 0.95)` are replaced by a
  learnable mask token, where `r̄` is the mean missing rate over the patches of the
  current batch, so τ is recomputed at every forward pass. Substitution happens in
  embedding space, after the patch projection and before the positional encoding is
  added.
- Attention scores are `Score(i, j) = (Qᵢ · Kⱼᵀ) / √d − α · rⱼ`, where `rⱼ` is the
  missing rate of key patch `j` and `α` is a learnable scalar, one per encoder layer,
  initialized to 1.0.
- Patch representations are aggregated by global average pooling before the linear
  classification layer.

Full hyperparameters are listed in Supplementary Table S8; the algorithm is given as
pseudocode in Supplementary Table S6.

## Data

The model is developed on MIMIC-IV and externally validated on MIMIC-III. Neither
dataset can be redistributed; both are available from PhysioNet under the credentialled
data use agreement. Each sample is a 24 × 29 matrix of hourly measurements paired with
a binary missing indicator of the same shape, with each ICU stay contributing three
windows, placed 1, 2 and 3 hours before onset or matched reference timepoint. Missing
entries are kept as missing throughout; no imputation is applied.

## Training

```bash
python run.py \
  --task_name classification --is_training 1 \
  --model MPTransformer --model_id sepsis --data <registered_loader_name> \
  --root_path <path_to_data> \
  --d_model 32 --n_heads 8 --e_layers 2 --d_ff 64 --dropout 0.1 \
  --batch_size 32 --train_epochs 10 --patience 3 --learning_rate 1e-4
```

Two implementation details:

- `Exp_Classification._build_model` sets `args.seq_len = 24`, so changing the
  observation window means editing that line rather than only passing a flag.
- `Exp_Classification.train` resolves the validation and test loaders to the same
  partition, so early stopping is computed on the reporting partition. This holds
  identically for every configuration reported in the paper.

## Requirements

`torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `shap`.
