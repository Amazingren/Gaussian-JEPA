# Getting started

All commands run from the repository root. The default branch contains the
current probabilistic method; earlier instructions remain on
[legacy/arxiv-v1](https://github.com/Amazingren/Gaussian-JEPA/tree/legacy/arxiv-v1).

## Environment

```bash
conda env create -f environment.yml
conda activate gaussian_jepa
python main.py --help
```

The reference environment is Python 3.9, PyTorch 2.0.1 and CUDA 11.8. Native
extensions require a compatible compiler, CUDA toolkit and visible GPU. The
[validation record](validation.md) states which environments have been checked.

## Data

Use ShapeSplatsV1 for pretraining and ModelNet Splats for classification.
Configure local paths without editing tracked files:

```bash
export SHAPENET55GS_PLY_ROOT=/path/to/shapesplat_ply
export MODELNETGS_PLY_ROOT=/path/to/modelsplat_ply
```

ModelNet layout:

```text
$MODELNETGS_PLY_ROOT/
  airplane/train/airplane_0001/point_cloud.ply
  airplane/test/airplane_0002/point_cloud.ply
```

ShapeNet IDs are listed in `datasets/shapenet_split/`; ModelNet category names
and splits are in `datasets/modelnet_split/`. `local.env.example` can be copied
to the ignored `local.env` file for persistent shell settings.

## Checkpoints and execution

See [CHECKPOINTS.md](../CHECKPOINTS.md) for the matching probabilistic checkpoint;
its public download is pending. The old deterministic file is not a substitute.

The root [README](../README.md#pretraining-and-classification) provides the
pretraining and classification commands. Configurations select ModelNet10 or
ModelNet40 and linear, MLP-3 or full transfer. Outputs go to the ignored
`experiments/` directory by default.

A single-object encoder example is:

```bash
python tools/extract_features.py --ply /path/to/point_cloud.ply \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth \
  --output outputs/object_features.npz --seed 0
```

It produces local tokens and a mean/max-pooled global embedding. It is an encoder
interface example, not the paper's standardized retrieval evaluation.
