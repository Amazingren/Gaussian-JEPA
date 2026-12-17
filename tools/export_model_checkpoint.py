#!/usr/bin/env python3
"""Export only model tensors, excluding optimizer state and training metadata."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.input,map_location='cpu',weights_only=True)
    state = checkpoint.get('base_model',checkpoint)
    if not state or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('Expected a non-empty tensor state dictionary')
    state = {k.removeprefix('module.'):v.detach().cpu().clone() for k,v in state.items()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'base_model':state},args.output)
    exported = torch.load(args.output,map_location='cpu',weights_only=True)
    assert list(exported)==['base_model']
    assert list(exported['base_model'])==list(state)
    assert all(torch.equal(v,exported['base_model'][k]) for k,v in state.items())
    manifest = {'format':'base_model tensor dictionary; no optimizer or run metadata',
                'source_sha256':digest(args.input),'export_sha256':digest(args.output),
                'export_bytes':args.output.stat().st_size,'tensors':len(state)}
    args.output.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
