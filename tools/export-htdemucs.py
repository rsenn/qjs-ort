#!/usr/bin/env python3
# export htdemucs_ft (demucs 4.1.0) to one ONNX graph per source
#
# demucs fetches the weights itself; the graphs take the waveform
# [1, 2, 343980] and return one source [1, 2, 343980], STFT and iSTFT
# included, as convolutions
#
#   usage: export-htdemucs.py [--check] [outdir]
#
#   needs: torch demucs onnx onnxscript (onnxruntime for --check)
import argparse
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

torch.backends.mha.set_fastpath_enabled(False)

from demucs.pretrained import get_model


class Separator(nn.Module):
    """htdemucs with real-valued STFT/iSTFT, returns source `index`."""

    def __init__(self, model, index):
        super().__init__()
        n, hop = model.nfft, model.hop_length
        length = int(model.segment * model.samplerate)
        frames = int(math.ceil(length / hop))
        t = torch.arange(n, dtype=torch.float64)
        window = torch.hann_window(n, dtype=torch.float64)
        k = torch.arange(n // 2, dtype=torch.float64)[:, None]
        phase = 2 * math.pi * k * t / n
        fwd = torch.cat([torch.cos(phase), -torch.sin(phase)]) * window / math.sqrt(n)
        double = torch.full((n // 2, 1), 2.0, dtype=torch.float64)
        double[0] = 1
        inv = torch.cat([torch.cos(phase) * double, -torch.sin(phase) * double]) * window / math.sqrt(n)
        # window^2 envelope of torch.istft, which also counts the 2 zero frames at each end
        env = F.conv_transpose1d(torch.ones(1, 1, frames + 4, dtype=torch.float64), (window * window)[None, None], stride=hop)[0, 0]
        start = hop // 2 * 3

        self.register_buffer('fwd', fwd.float()[:, None])
        self.register_buffer('inv', inv.float()[:, None])
        self.register_buffer('env', env[n // 2 + start:n // 2 + start + length].float())
        self.model, self.index = model, index
        self.nfft, self.hop, self.length, self.frames, self.start = n, hop, length, frames, start

        model._spec = self.spec
        model._magnitude = self.magnitude
        model._mask = self.mask
        model._ispec = self.ispec

    def spec(self, x):
        B, C, L = x.shape
        pad = self.start
        x = F.pad(x, (pad, pad + self.frames * self.hop - L), mode='reflect')
        z = F.conv1d(x.reshape(B * C, 1, -1), self.fwd, stride=self.hop)
        return z.reshape(B, C, 2, self.nfft // 2, self.frames)

    def magnitude(self, z):
        B, C, _, Fr, T = z.shape
        return z.reshape(B, C * 2, Fr, T)

    def mask(self, z, m):
        B, S, C, Fr, T = m.shape
        return m.reshape(B, S, C // 2, 2, Fr, T)

    def ispec(self, z, length=None, scale=0):
        B, S, C, _, Fr, T = z.shape
        z = z[:, self.index].reshape(B * C, 2 * Fr, T)
        x = F.conv_transpose1d(z, self.inv, stride=self.hop)
        x = x[..., self.start:self.start + self.length] / self.env
        return x.reshape(B, 1, C, self.length)

    def forward(self, mix):
        return self.model(mix)[:, self.index]


def check(path, reference, mix):
    import numpy as np
    import onnxruntime

    session = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider'])
    out = session.run(None, {'mix': mix.numpy()})[0]
    diff = np.abs(out - reference).max()
    print(f'{path}: max |ORT - torch| {diff:.2e}, peak {np.abs(reference).max():.3f}', flush=True)
    return diff


def main():
    ap = argparse.ArgumentParser(description='export htdemucs_ft to ONNX')
    ap.add_argument('outdir', nargs='?', default=os.path.join(os.path.dirname(__file__), '..', 'models', 'htdemucs_ft'))
    ap.add_argument('--check', action='store_true', help='compare each graph with the unpatched model on noise')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    bag = get_model('htdemucs_ft')
    for i, name in enumerate(bag.sources):
        # the bag weights are one-hot: model i contributes source i only
        assert bag.weights[i] == [float(i == j) for j in range(len(bag.sources))]
        model = bag.models[i].cpu().eval()
        path = os.path.join(args.outdir, name + '.onnx')
        length = int(model.segment * model.samplerate)
        torch.manual_seed(i)
        mix = torch.randn(1, 2, length) * 0.3
        reference = None
        if args.check:
            with torch.no_grad():
                reference = model(mix)[:, i].numpy()
        with torch.no_grad():
            torch.onnx.export(Separator(model, i).eval(), (mix,), path, input_names=['mix'], output_names=['source'],
                              opset_version=18, dynamo=True, external_data=False)
        print('wrote', path, flush=True)
        if args.check:
            check(path, reference, mix)


if __name__ == '__main__':
    main()

# parts of this file are ported from demucs (https://github.com/adefossez/demucs),
# MIT License
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
