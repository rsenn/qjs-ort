#!/usr/bin/env python3
"""Exports a trained inverse synth model (train/synth-params.py) to ONNX, for ort.so and onnxruntime-web.

    python3 train/onnx_export.py out/synth-params.nnw [out/synth-params.onnx]

Writes <name>.onnx and <name>.meta.json (the .nnw meta: spec, feature config, pitch scaling, head layout). The graph
takes the raw log-mel [batch, frames, nMels] and the MIDI note [batch], and returns the raw head output
[batch, outputs] like nn/models/synth-params.js `forward()`; the normalisation of both inputs is inside the graph.
Sigmoid and argmax stay in JS (`decodeHead`), as with the pure-JS model. train/synth-params.py calls export() at
the end of a training run.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'nn'))
from nnw import read_nnw


class Wrapped(nn.Module):
    """net plus the input normalisation, so the ONNX inputs are raw features and a MIDI note"""

    def __init__(self, net, mean, std, center, scale):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.as_tensor(mean))
        self.register_buffer('std', torch.as_tensor(std))
        self.center, self.scale = float(center), float(scale)

    def forward(self, mel, midi):
        return self.net((mel - self.mean) / self.std, (midi - self.center) / self.scale)


def export(net, mean, std, meta, path):
    net = net.cpu().eval()
    w = Wrapped(net, mean, std, meta['pitch']['center'], meta['pitch']['scale']).eval()
    frames, n_mels = int(meta['frames']), int(meta['features']['nMels'])
    mel, midi = torch.zeros(1, frames, n_mels), torch.full((1,), 60.0)
    torch.onnx.export(w, (mel, midi), path, input_names=['mel', 'midi'], output_names=['out'], opset_version=17,
                      dynamic_axes={'mel': {0: 'batch'}, 'midi': {0: 'batch'}, 'out': {0: 'batch'}}, dynamo=False)
    side = os.path.splitext(path)[0] + '.meta.json'
    with open(side, 'w') as f:
        json.dump(meta, f, indent=1)
        f.write('\n')
    return side


def load_net(nnw):
    """the Net of train/synth-params.py with the weights of a .nnw, and its meta"""
    spec = importlib.util.spec_from_file_location('synth_params_train', os.path.join(here, 'synth-params.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta, t = read_nnw(nnw)
    n_out = len(meta['floats']) + sum(meta['choiceSizes'])
    net = mod.Net(int(meta['features']['nMels']), int(meta['frames']), n_out)
    net.load_state_dict({k: torch.tensor(np.array(v)) for k, v in t.items() if not k.startswith('norm.')})
    return net, np.asarray(t['norm.mean']), np.asarray(t['norm.std']), meta


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + '.onnx'
    net, mean, std, meta = load_net(src)
    print('wrote', dst, 'and', export(net, mean, std, meta, dst))
