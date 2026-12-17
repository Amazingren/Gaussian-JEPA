#!/usr/bin/env python3
"""Check the registry, checkpoint, teacher and predictor on pre-grouped CPU inputs.

This is a compatibility check, not a dataset evaluation or a CUDA grouping test.
The native operators are replaced by sentinels that raise if called. The real
encoder/predictor and losses run unchanged in PyTorch, with canonical dimensions.
"""
import argparse
from pathlib import Path
import sys
import types

import torch
import yaml
from easydict import EasyDict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-transfer', action='store_true',
                        help='Also build all six new transfer configs and check encoder loading')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    torch.set_num_threads(4)
    torch.manual_seed(7)

    def native_only(*a, **kw):
        raise RuntimeError('Native grouping is outside this CPU check')
    pointnet = types.ModuleType('pointnet2_ops')
    pointnet.pointnet2_utils = types.SimpleNamespace(
        furthest_point_sample=native_only, gather_operation=native_only)
    sys.modules['pointnet2_ops'] = pointnet
    knn = types.ModuleType('knn_cuda')
    knn.KNN = native_only
    sys.modules['knn_cuda'] = knn

    from models import MODELS, build_model_from_cfg
    config = EasyDict(yaml.safe_load((root/'cfgs/pretrain/gaussian_jepa.yaml').read_text()))
    config.model.norm_attribute = config.dataset.train.others.norm_attribute
    model = build_model_from_cfg(config.model).cpu().eval()
    assert MODELS.get('GaussianJEPA') is type(model), 'Default alias must select the current model'
    if args.checkpoint:
        # weights_only supports both the sanitized export and a tensor-only
        # base_model training checkpoint. Do not unpickle untrusted objects.
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        state = checkpoint.get('base_model', checkpoint)
        model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()}, strict=True)

    neighborhood = torch.randn(1,64,32,14)
    centers = torch.randn(1,64,3)
    with torch.no_grad():
        teacher = model.teacher_encoder.forward_all(neighborhood, centers)
        masks, union = model.mask_sampler(centers, noaug=False)
        context = model.pred_input_proj(model.JEPA_encoder.forward_context(neighborhood, centers, union))
        pos_context = model.predictor_pos_embed(centers[~union].reshape(1,32,3))
        mask = masks[0]
        hidden = int(mask.sum())
        queries = model.query_token.expand(1, hidden, -1)
        positions = torch.cat([pos_context,model.predictor_pos_embed(centers[mask].reshape(1,hidden,3))],1)
        predicted = model.predictor(torch.cat([context,queries],1), positions, hidden)
        mu = model.pred_geo_out(predicted)
        logvar = model.pred_geo_logvar(predicted).clamp(-7,7)
        target = torch.nn.functional.layer_norm(model.teacher_geo_proj(teacher),(384,))[mask].reshape(1,hidden,384)
        assert torch.isfinite(mu).all() and torch.isfinite(logvar).all()
        assert sum(int(m.sum()) for m in masks)==32 and int(union.sum())==32

    # Verify the paper's direct mean gradient at beta=1, independently of the
    # predictor's shared layers and of the learned variance's value.
    mean = mu.detach().requires_grad_()
    lv = logvar.detach().requires_grad_()
    loss = model._beta_nll(mean, lv, target)
    actual, variance_gradient = torch.autograd.grad(loss,(mean,lv))
    expected = (mean-target)/mean.numel()
    torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-5)
    assert torch.isfinite(variance_gradient).all()
    if args.output:
        torch.save({'teacher':teacher, 'mu':mu, 'logvar':logvar,
                    'union':union, 'mean_gradient':actual},args.output)
    if args.check_transfer:
        if args.checkpoint is None:
            raise ValueError('--check-transfer requires --checkpoint')
        encoder_state = {k.removeprefix('module.').removeprefix('JEPA_encoder.'):v
                         for k,v in state.items()
                         if k.removeprefix('module.').startswith('JEPA_encoder.')}
        paths = sorted((root/'cfgs/finetune').glob('*.yaml'))
        assert len(paths)==6
        for path in paths:
            cfg = EasyDict(yaml.safe_load(path.read_text()))
            downstream = build_model_from_cfg(cfg.model).cpu()
            result = downstream.load_state_dict(encoder_state,strict=False)
            assert not result.unexpected_keys,(path,result.unexpected_keys)
            assert all(k in ('cls_token','cls_pos') or k.startswith('cls_head_finetune.')
                       for k in result.missing_keys),(path,result.missing_keys)
            loaded = downstream.state_dict()
            assert all(torch.equal(v,loaded[k]) for k,v in encoder_state.items()),path
            del downstream
        print('PASS: all six transfer configurations construct and load every student-encoder tensor')
    print('PASS: current registry aliases; canonical 32/64 mask; real CPU teacher/predictor; beta=1 gradient'
          + ('; strict checkpoint load' if args.checkpoint else '; checkpoint not supplied'))


if __name__ == '__main__':
    main()
