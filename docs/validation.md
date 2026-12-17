# Validation status

This record concerns the current probabilistic model. It does not inherit the
older deterministic release's CUDA validation claims.

## CPU compatibility

The CPU checks passed during release preparation. They cover strict loading of the matching 407-tensor checkpoint,
the canonical 32/64 token mask, teacher/predictor execution, the β=1 direct mean
gradient and construction/loading of all six classification configurations.
The check runs real PyTorch model code on pre-grouped synthetic inputs. Native
operator sentinels raise if invoked; this check does not exercise CUDA grouping.

The compatibility environment used during preparation is Python 3.13 with
PyTorch 2.9.1. The reference training environment in `environment.yml` is
Python 3.9 / PyTorch 2.0.1 / CUDA 11.8. Compatibility in the former does not
certify the latter's native extensions.

The seven implementation dependencies also pass an algorithm-AST comparison
after class/import renaming and removal of research annotations. On identical
pre-grouped CPU inputs, all four forward loss terms, all 245 gradient tensors
and the EMA teacher update are bit-identical to the research implementation.
This additionally exercises the soft target and grounding branches.

## Native CUDA

A native CUDA forward/backward check for the current implementation is pending.
The supplied command requires no dataset:

```bash
python tools/smoke_test_release.py \
  --checkpoint checkpoints/gaussian_jepa_probabilistic_ep300.pth
```

Task accuracies have not been remeasured during source release preparation.
