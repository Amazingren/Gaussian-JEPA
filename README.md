<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme-header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme-header.svg">
    <img src="assets/readme-header.svg" width="100%" alt="Gaussian-JEPA — Predict the object. Represent the uncertainty.">
  </picture>
</p>

<div align="center">

### Probabilistic Latent Prediction for Self-Supervised Learning<br>on 3D Gaussian Splats

<a href="https://amazingren.github.io/">Bin Ren</a><sup>1</sup> ·
<a href="https://qimaqi.github.io/">Qi Ma</a><sup>2</sup> ·
<a href="https://unique1i.github.io/">Yue Li</a><sup>3</sup> ·
<a href="https://scholar.google.com/citations?user=rL9CaNwAAAAJ&hl=en&oi=ao">Zongyan Han</a><sup>1</sup> ·
<a href="https://liyidi.github.io/">Yidi Li</a><sup>4</sup><br>
<a href="https://scholar.google.com/citations?user=y3Bpp1IAAAAJ&hl=en">Yuqian Fu</a><sup>5</sup> ·
<a href="https://scholar.google.com/citations?user=_KlvMVoAAAAJ&hl=en">Rao Muhammad Anwer</a><sup>1</sup> ·
<a href="https://scholar.google.com/citations?user=yqsvxQgAAAAJ&hl=en">Theo Gevers</a><sup>3</sup> ·
<a href="https://scholar.google.com/citations?user=zvaeYnUAAAAJ&hl=en">Fahad Shahbaz Khan</a><sup>1</sup> ·
<a href="https://scholar.google.com/citations?user=M59O9lkAAAAJ&hl=en">Salman Khan</a><sup>1</sup>

<sup>1</sup>MBZUAI &nbsp; · &nbsp; <sup>2</sup>ETH Zürich &nbsp; · &nbsp;
<sup>3</sup>University of Amsterdam<br>
<sup>4</sup>Taiyuan University of Technology &nbsp; · &nbsp; <sup>5</sup>KAUST

[![Project page](https://img.shields.io/badge/Project_page-Explore_in_3D-ac482e?style=flat-square)](https://amazingren.github.io/Gaussian-JEPA/)
[![Paper](https://img.shields.io/badge/arXiv-2608.15651-202d38?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.15651)
[![Source release](https://img.shields.io/badge/Source-v2.0.0-202d38?style=flat-square)](https://github.com/Amazingren/Gaussian-JEPA/tree/v2.0.0)

[Overview](#overview) &nbsp; / &nbsp; [Results](#results) &nbsp; / &nbsp;
[Quick start](#quick-start) &nbsp; / &nbsp; [Documentation](#documentation) &nbsp; / &nbsp;
[Release scope](#release-scope)

</div>

## Overview

**One object admits many Gaussian parameterizations. What should its representation learn?**
Gaussian-JEPA predicts a distribution over the representation of each hidden
region of a 3D Gaussian asset. It learns object features through the predicted
mean and estimates latent prediction error through the variance.

<p align="center">
  <img src="assets/gaussian_jepa_probabilistic_framework.webp" width="100%"
       alt="Gaussian-JEPA method: visible Gaussian tokens enter the context encoder; an EMA teacher supplies targets; the predictor estimates a mean and variance for each hidden region.">
</p>

*From Gaussian parameters to object representations.* An EMA teacher supplies
grounded feature targets; the predictor learns hidden-region means and variances
from visible context. At β=1, the mean retains the direct gradient of latent regression.

| Learn the object | Predict what is missing | Represent uncertainty |
|---|---|---|
| Feature targets reduce sensitivity to the choice of Gaussian parameters. | Hidden-region prediction supports reasoning from incomplete observations. | Variance estimates how predictable a region is from visible context. |

## Results

Selected results from the revised manuscript, with the **same encoder, data and
pretraining epochs** as Gaussian-MAE. Classification and retrieval use separate
evaluation protocols.

| Evaluation | Gaussian-MAE | **Gaussian-JEPA** |
|:---|---:|---:|
| **Frozen representations** | | |
| ModelNet40 · linear probe (%) | 88.97 ± 0.27 | **89.70 ± 0.13** |
| ModelNet40 · MLP-3 probe (%) | 87.72 ± 0.17 | **90.61 ± 0.15** |
| Zero-training category retrieval · mAP (%) | 44.85 | **50.35** |
| **Incomplete observations** | | |
| Retrieval with 55% missing · R@1 (%) | 19.80 | **42.79** |
| ↳ With predicted hidden features · R@1 (%) | — | **60.78** |
| **Full fine-tuning** | | |
| ModelNet40 · accuracy (%) | 92.54 ± 0.13 | **92.58 ± 0.06** |

Classification uses one pretraining checkpoint and three downstream seeds.
The primary gains are in frozen object-level probes and incomplete observations;
full fine-tuning is comparable. The paper also reports settings where baselines
perform better. These are manuscript results, not task accuracies remeasured
during release checks.

## Quick start

### Installation

```bash
git clone https://github.com/Amazingren/Gaussian-JEPA.git
cd Gaussian-JEPA
conda env create -f environment.yml
conda activate gaussian_jepa
```

Reference environment: **Python 3.9 · PyTorch 2.0.1 · CUDA 11.8**.
Training requires CUDA and the native grouping dependencies in
[`environment.yml`](environment.yml). Follow the [setup guide](docs/getting_started.md)
for data layout and installation checks.

```bash
export SHAPENET55GS_PLY_ROOT=/path/to/shapesplat_ply
export MODELNETGS_PLY_ROOT=/path/to/modelsplat_ply
```

### Pretraining and classification

**Pretrain on ShapeNet55-GS**

```bash
python main.py --config cfgs/pretrain/gaussian_jepa.yaml \
  --exp_name gaussian_jepa --launcher none --seed 0
```

**Run a frozen linear probe on ModelNet40**

The command below requires a matching probabilistic checkpoint. Its public
download is **pending**; see [checkpoint status](CHECKPOINTS.md).

```bash
python main.py --config cfgs/finetune/modelnet40_linear.yaml \
  --finetune_model --ckpts checkpoints/gaussian_jepa_probabilistic_ep300.pth \
  --exp_name modelnet40_linear --seed 0
```

`GaussianJEPA` selects the probabilistic model. Six configurations cover
ModelNet10/40 linear, MLP-3 and full transfer. Canonical pretraining uses
1,024 Gaussians, all 14 attributes, 64 groups of 32, hidden blocks `[11,9,7,5]`,
batch 256 and 300 epochs. See the [configuration reference](docs/probabilistic.md).

## Documentation

| Resource | What you will find |
|:---|:---|
| [Getting started](docs/getting_started.md) | Environment, data layout and single-object feature extraction |
| [Method & configuration](docs/probabilistic.md) | Architecture, targets, objective and transfer recipes |
| [Checkpoints](CHECKPOINTS.md) | Download status, model-only format and loading contract |
| [Model card](MODEL_CARD.md) | Intended use, input format and limitations |
| [Validation](docs/validation.md) | Completed compatibility checks and pending native CUDA checks |

## Release scope

**`main` contains the revised probabilistic method.** The earlier deterministic
implementation and its results remain available on
[`legacy/arxiv-v1`](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).
Use matching code and weights for each version.

| Component | Availability |
|:---|:---|
| Probabilistic model & pretraining runner | Included |
| ModelNet10/40 · linear, MLP-3 & full transfer | Included |
| Single-object encoder feature extraction | Included |
| Matching pretrained weights | Public download pending |
| Revised completion, segmentation, partial retrieval & uncertainty evaluation scripts | Pending |

The old task scripts remain in the v1 archive and do not reproduce the revised
paper. The complete current model requires probabilistic weights; original
deterministic weights are incompatible. CPU compatibility checks are documented
in the [validation record](docs/validation.md); native CUDA validation is pending.

<details>
<summary><strong>Checkpoint compatibility checks</strong></summary>

With the matching checkpoint available locally:

```bash
python tools/check_probabilistic_cpu.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth --check-transfer

python tools/smoke_test_release.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth
```

These checks require no training dataset and do not reproduce task accuracies.
The second command requires CUDA and the native dependencies.

</details>

## Citation

Please use the citation exported by the
[latest arXiv record](https://arxiv.org/abs/2608.15651).
The link always follows the latest public version. The probabilistic method
updates the deterministic release; keep their results separate.

## Acknowledgments & license

This work builds on [ShapeSplat / Gaussian-MAE](https://github.com/qimaqi/ShapeSplat-Gaussian_MAE)
and [Point-MAE](https://github.com/Pang-Yatian/Point-MAE).
The original [CC BY-SA 4.0 license](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md) are retained.
