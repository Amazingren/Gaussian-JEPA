# Probabilistic Gaussian-JEPA

`GaussianJEPA` is the default model; `GaussianJEPAProbabilistic` is an explicit
alias for the same implementation. Classification uses
`PointTransformer_GaussianJEPA`. The old deterministic method is available on
[legacy/arxiv-v1](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).

## Configuration

| Component | Canonical value |
|---|---|
| Input | 1,024 Gaussians, all 14 attributes |
| Grouping | xyz FPS; 64 groups of 32 nearest neighbors |
| Hidden tokens | Four disjoint blocks `[11,9,7,5]`, 32/64 tokens |
| Encoder | 12 layers, width 384, 6 heads |
| Teacher | One full-token EMA pass; momentum 0.996 to 0.9999 |
| Predictor | 6 layers, width 192, 6 heads |
| Targets | Grounded geo/app projections and soft mean of last 6 teacher layers |
| Output | A 384-D mean and scalar variance per target space and hidden token |
| Objective | β-NLL, β=1; soft weight 1; grounding weight 0.1 |
| Log variance | Initialized at zero, clamped to [-7,7] |
| Optimization | AdamW, lr 0.001, weight decay 0.05, batch 256, 300 epochs |

Both projected target spaces read all attributes. Their names do not mean
separate input-channel subsets. Token blocks are disjoint in indices; their
primitive neighborhoods may overlap. `target_sizes` determines the actual 50%
mask; the inherited `mask_ratio: 0.55` field does not override these sizes.

Pretraining normalizes all five attribute groups. Classification and encoder
feature extraction use the downstream xyz normalization. The training runner
passes normalization settings into the model and updates the EMA teacher after
optimizer steps. Use the canonical configuration rather than optional switches
in the implementation dependencies.

At β=1 the direct gradient with respect to the predicted mean equals latent
regression. Variance still backpropagates through shared predictor layers, so
this is not a claim of identical training trajectories.

## Commands

Run from the repository root:

```bash
python main.py --config cfgs/pretrain/gaussian_jepa.yaml \
  --exp_name gaussian_jepa --launcher none --seed 0

python main.py --config cfgs/finetune/modelnet40_linear.yaml \
  --finetune_model --ckpts checkpoints/gaussian_jepa_probabilistic_ep300.pth \
  --exp_name modelnet40_linear --seed 0
```

Change the classification filename to select ModelNet10/40 and linear, MLP-3
or full transfer. Linear and MLP-3 probes freeze non-classification parameters; the class token,
class position and classifier remain trainable. Full transfer adapts the encoder.
The reference runner selects the best test-split epoch, as disclosed in the
manuscript. A single command does not aggregate the three downstream seeds.

This source release does not yet include the revised completion, segmentation,
retrieval or uncertainty evaluation pipelines. See the [release scope](../README.md#release-scope).
