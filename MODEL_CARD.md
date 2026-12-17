# Gaussian-JEPA model card

## Model

Probabilistic Gaussian-JEPA learns object-level 3D Gaussian representations by
predicting distributions over hidden token features. The released architecture
uses a 12-layer, width-384 encoder, a six-layer predictor, an EMA teacher,
grounded projected targets and a soft target from the last six teacher layers.
The canonical pretraining run uses ShapeNet55-GS and 300 epochs.

Input consists of 1,024 Gaussians with xyz, opacity, scale, unit quaternion and
degree-0 spherical-harmonic coefficients: 14 values per primitive. The tokenizer
forms 64 xyz-centered groups of 32 neighbors; 32 tokens are hidden during
pretraining. A global encoder representation concatenates mean/max pooling.
The predictor produces per-space hidden-token means and scalar variances.

## Use and scope

The current source supports pretraining, ModelNet10/40 classification and
single-object encoder feature extraction. Revised scripts for the other paper
evaluations are not yet included. Matching weights and their download status
are documented in [CHECKPOINTS.md](CHECKPOINTS.md).

The experiments concern synthetic, object-level assets at small primitive
budgets. Scene-level data, real captures and independently fitted versions of
the same content remain open directions. Lower target ambiguity does not imply
exact encoder invariance; predicted variance is not a universal anomaly score.

Pretraining and downstream normalization differ; use the matching configurations.
The model, data distribution and checkpoint version must be identified when
reporting results. [Validation](docs/validation.md) records compatibility checks,
not independently reproduced task accuracies.

## Attribution

The source retains the original [license](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md). Cite the
[latest arXiv record](https://arxiv.org/abs/2608.15651). Earlier deterministic
code and results are preserved on [legacy/arxiv-v1](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).
