#!/usr/bin/env python3
# export the ByteDance piano transcriber (piano_transcription_inference
# 0.0.6) to one ONNX graph
#
# The graph takes 10 s of 16 kHz mono [1, 160000] and returns the note and
# pedal curves [1, 1001, 88 or 1], mel spectrogram included
#
#   usage: export-piano.py [--check] [checkpoint] [outfile]
#
#   The checkpoint is a pickle, it is only loaded when its md5 matches
#   needs: torch piano_transcription_inference onnx onnxscript
#   (onnxruntime for --check)
import argparse
import hashlib
import os
import sys

import torch
from torch import nn

from piano_transcription_inference.models import Note_pedal

MD5 = '22b961b77c1878239fec963362097045'
NAMES = ['reg_onset_output', 'reg_offset_output', 'frame_output', 'velocity_output',
         'reg_pedal_onset_output', 'reg_pedal_offset_output', 'pedal_frame_output']


class Tuple(nn.Module):
    """the model's output dict as a tuple in NAMES order"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        out = self.model(audio)
        return tuple(out[n] for n in NAMES)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='export the piano transcriber to ONNX')
    ap.add_argument('checkpoint', nargs='?',
                    default=os.path.expanduser('~/piano_transcription_inference_data/note_F1=0.9677_pedal_F1=0.9186.pth'))
    ap.add_argument('outfile', nargs='?', default=os.path.join(here, '..', 'models', 'piano-transcription', 'note-pedal.onnx'))
    ap.add_argument('--check', action='store_true', help='compare the graph with torch on noise')
    args = ap.parse_args()

    with open(args.checkpoint, 'rb') as f:
        digest = hashlib.file_digest(f, 'md5').hexdigest()
    if digest != MD5:
        sys.exit(f'{args.checkpoint}: md5 {digest}, expected {MD5}; not loading it')

    model = Note_pedal(frames_per_second=100, classes_num=88)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model']
    for part in ('note_model', 'pedal_model'):
        missing, unexpected = getattr(model, part).load_state_dict(state[part], strict=False)
        print(f'{part}: missing {missing}, unexpected {unexpected}')
    model = Tuple(model).eval()

    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    torch.manual_seed(0)
    audio = torch.randn(1, 160000) * 0.1
    with torch.no_grad():
        reference = model(audio) if args.check else None
        torch.onnx.export(model, (audio,), args.outfile, input_names=['audio'], output_names=NAMES,
                          opset_version=17, dynamo=False)
    print('wrote', args.outfile)

    if args.check:
        import numpy as np
        import onnxruntime

        session = onnxruntime.InferenceSession(args.outfile, providers=['CPUExecutionProvider'])
        for name, out, ref in zip(NAMES, session.run(None, {'audio': audio.numpy()}), reference):
            print(f'{name} {out.shape}: max |ORT - torch| {np.abs(out - ref.numpy()).max():.2e}')


if __name__ == '__main__':
    main()
