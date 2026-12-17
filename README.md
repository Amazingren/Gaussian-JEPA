<div align="center">

# Gaussian-JEPA

### Probabilistic Latent Prediction for Self-Supervised Learning on 3D Gaussian Splats

**<a href="https://amazingren.github.io/">Bin Ren</a><sup>1</sup>,
<a href="https://qimaqi.github.io/">Qi Ma</a><sup>2</sup>,
<a href="https://unique1i.github.io/">Yue Li</a><sup>3</sup>,
<a href="https://scholar.google.com/citations?user=rL9CaNwAAAAJ&hl=en&oi=ao">Zongyan Han</a><sup>1</sup>,
<a href="https://liyidi.github.io/">Yidi Li</a><sup>4</sup>,
<a href="https://scholar.google.com/citations?user=y3Bpp1IAAAAJ&hl=en">Yuqian Fu</a><sup>5</sup>**<br>
**<a href="https://scholar.google.com/citations?user=_KlvMVoAAAAJ&hl=en">Rao Muhammad Anwer</a><sup>1</sup>,
<a href="https://scholar.google.com/citations?user=yqsvxQgAAAAJ&hl=en">Theo Gevers</a><sup>3</sup>,
<a href="https://scholar.google.com/citations?user=zvaeYnUAAAAJ&hl=en">Fahad Shahbaz Khan</a><sup>1</sup>,
<a href="https://scholar.google.com/citations?user=M59O9lkAAAAJ&hl=en">Salman Khan</a><sup>1</sup>**

<sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence (MBZUAI) &nbsp;&nbsp;
<sup>2</sup>ETH Zürich &nbsp;&nbsp;
<sup>3</sup>University of Amsterdam<br>
<sup>4</sup>Taiyuan University of Technology &nbsp;&nbsp;
<sup>5</sup>King Abdullah University of Science and Technology (KAUST)

[![Project Page](https://img.shields.io/badge/Project-Page-176B63?logo=googlechrome&logoColor=white)](https://amazingren.github.io/Gaussian-JEPA/)
[![arXiv](https://img.shields.io/badge/arXiv-2608.15651-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.15651)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/Amazingren/Gaussian-JEPA)
[![Documentation](https://img.shields.io/badge/Docs-Getting_Started-176B63?logo=readthedocs&logoColor=white)](docs/probabilistic.md)
<br>
[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C?logo=pytorch&logoColor=white)](environment.yml)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white)](environment.yml)
[![License](https://img.shields.io/badge/License-CC_BY--SA_4.0-8A2BE2)](LICENSE)
<br>
</div>

The default branch implements **probabilistic Gaussian-JEPA** for the revised
manuscript. The earlier deterministic implementation, results and instructions
are preserved on [legacy/arxiv-v1](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).
Use the matching version of the code and weights.

Gaussian-JEPA predicts a distribution over the representation of each hidden
region of a 3D Gaussian asset. Its mean learns object features and its variance
estimates latent prediction error given visible context. The method combines
a full-token EMA teacher pass, grounded projected targets, a soft target from
the last six teacher layers, and a six-layer probabilistic predictor. At β=1,
the mean retains the direct gradient of latent regression.

<p align="center">
  <img src="assets/gaussian_jepa_probabilistic_framework.webp" width="900"
       alt="Probabilistic Gaussian-JEPA with grounded targets and mean/variance prediction">
</p>

## Installation

```bash
git clone https://github.com/Amazingren/Gaussian-JEPA.git
cd Gaussian-JEPA
conda env create -f environment.yml
conda activate gaussian_jepa
```

The training pipeline requires CUDA and the native grouping dependencies listed
in `environment.yml`. See [getting started](docs/getting_started.md) for data
layout and installation checks.

```bash
export SHAPENET55GS_PLY_ROOT=/path/to/shapesplat_ply
export MODELNETGS_PLY_ROOT=/path/to/modelsplat_ply
```

## Pretraining and classification

```bash
python main.py --config cfgs/pretrain/gaussian_jepa.yaml \
  --exp_name gaussian_jepa --launcher none --seed 0

python main.py --config cfgs/finetune/modelnet40_linear.yaml \
  --finetune_model --ckpts checkpoints/gaussian_jepa_probabilistic_ep300.pth \
  --exp_name modelnet40_linear --seed 0
```

`GaussianJEPA` selects the probabilistic model. Six classification configurations
cover ModelNet10/40 linear, MLP-3 and full transfer. Pretraining uses 1,024
Gaussians, all 14 attributes, 64 groups of 32, hidden blocks `[11,9,7,5]`, batch
256 and 300 epochs. See [method and configuration](docs/probabilistic.md).

## Results

These values reproduce the revised manuscript; they are not measurements from
the release compatibility checks.

| Evaluation | Gaussian-MAE | Gaussian-JEPA |
|---|---:|---:|
| ModelNet40 linear probe (%) | 88.97 ± 0.27 | 89.70 ± 0.13 |
| ModelNet40 MLP-3 probe (%) | 87.72 ± 0.17 | 90.61 ± 0.15 |
| ModelNet40 full fine-tuning (%) | 92.54 ± 0.13 | 92.58 ± 0.06 |
| Zero-training category retrieval (mAP, %) | 44.85 | 50.35 |
| Retrieval with 55% missing (R@1, %) | 19.80 | 42.79 |
| Same retrieval with predicted hidden features (R@1, %) | — | 60.78 |

Classification means use one pretraining checkpoint and three downstream seeds.
Retrieval uses different protocols, detailed in the paper. The main advantages
concern accessible object semantics and incomplete observations; the paper also
reports settings where the baselines perform better.

## Checkpoints and validation

The new model requires the matching **probabilistic** checkpoint. Its public
download is pending; the original deterministic weights are incompatible with
the complete current model. [CHECKPOINTS.md](CHECKPOINTS.md) records the model-only
artifact's digest and loading contract.

```bash
python tools/check_probabilistic_cpu.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth --check-transfer

python tools/smoke_test_release.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth
```

[Validation status](docs/validation.md) distinguishes completed CPU checks from
native CUDA checks. These commands do not train on a dataset or reproduce task
accuracies.

## Release scope

This update provides the probabilistic model, pretraining runner, six ModelNet
transfer recipes and single-object encoder feature extraction. Updated scripts
for the additional paper evaluations—including completion, segmentation,
partial retrieval and uncertainty analysis—will follow. The earlier task scripts
remain in the [v1 archive](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1);
they should not be used as revised-paper reproduction commands.

## Citation and attribution

Use the citation exported by the [latest arXiv record](https://arxiv.org/abs/2608.15651).
The arXiv link follows the latest public version. The revision updates the
method; its results should be kept separate from the deterministic release.

This work builds on [ShapeSplat / Gaussian-MAE](https://github.com/qimaqi/ShapeSplat-Gaussian_MAE)
and [Point-MAE](https://github.com/Pang-Yatian/Point-MAE). The original
[license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) are retained.
