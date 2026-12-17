# Probabilistic checkpoint

Public download: **pending**. The matching model-only checkpoint is
`gaussian_jepa_probabilistic_ep300.pth`.

| Property | Value |
|---|---|
| Model | Probabilistic Gaussian-JEPA |
| Pretraining | ShapeNet55-GS, 1,024 Gaussians, 300 epochs |
| State tensors | 407 under `checkpoint["base_model"]` |
| Export size | 189,080,579 bytes |
| SHA-256 | `02bc60823c9f1f473bf573a0d0cc5a14424845c50846a3a9a417ac043cd6a901` |

The model-only export contains the student, teacher, predictor and projection
heads. Optimizer state, metrics, host paths and run metadata are excluded. It
supports initialization and evaluation, not an optimizer-identical resume.
The direct check loads every tensor strictly, without renaming model keys.

```bash
sha256sum checkpoints/gaussian_jepa_probabilistic_ep300.pth
python tools/check_probabilistic_cpu.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth --check-transfer
```

Classification loaders extract `JEPA_encoder.*`; an encoder-only checkpoint
cannot provide predicted hidden features or uncertainty. The older deterministic
checkpoint belongs to the [v1 archive](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).

For trusted training checkpoints, a model-only export can be produced with:

```bash
python tools/export_model_checkpoint.py --input /path/to/training.pth \
  --output checkpoints/gaussian_jepa_probabilistic_ep300.pth
```

The exporter refuses to overwrite an existing file and emits a digest manifest.
Equivalent PyTorch re-exports may have different container hashes; verify the
exact distributed file.
