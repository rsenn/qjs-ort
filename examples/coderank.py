#!/usr/bin/env python3
"""
examples/coderank.py - index a source tree with CodeRankEmbed (Python version).

Usage:
  python examples/coderank.py [ROOT] [options]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SKIP_DIRS = {'.git', 'node_modules', 'models', 'out', 'build', 'third_party', '__pycache__', '.migration-state'}
SOURCE_EXT = {'.c', '.h', '.cc', '.cpp', '.hpp', '.js', '.mjs', '.cjs', '.ts', '.jsx', '.tsx',
              '.py', '.sh', '.cmake', '.txt', '.md', '.json', '.yml', '.yaml', '.html', '.css'}
EXTRA_NAMES = {'CMakeLists.txt', 'Makefile', 'README.md', 'LICENSE', 'CLAUDE.md', 'PROMPTS.md', 'TODO.md'}

DEFAULT_QUERY = 'Represent this query for searching relevant code: parse JSON config'
DEFAULT_MODEL = 'models/sirasagi62--code-rank-embed-onnx'

USAGE = """usage: python examples/coderank.py [ROOT] [options]

Index every directory (including ROOT itself) and source file under ROOT with
CodeRankEmbed, rank them against a query, and write <ROOT>/.coderank-index.json.

arguments:
  ROOT                 directory to index, default "."

options:
  -q, --query TEXT     query text to rank against
                       (default: "Represent this query for searching relevant code: parse JSON config")
  --max-files N        maximum number of source files to embed, default 2000
  --model DIR          CodeRankEmbed model directory
                       (default: models/sirasagi62--code-rank-embed-onnx)
  -v, --verbose        log every step to stderr (model load, tokenizer, walk,
                       each encode, ranking, file write)
  -h, --help           print this help and exit

output:
  stdout               top 20 ranked directories and files with cosine similarity
  stderr               progress and diagnostics (only with --verbose, plus errors)
  <ROOT>/.coderank-index.json   query vector, directory vectors, file vectors
"""


def is_source_file(name: str) -> bool:
    if name in EXTRA_NAMES:
        return True
    return Path(name).suffix.lower() in SOURCE_EXT


def walk_tree(root: Path, max_files: int, log):
    dirs = []   # list of dicts: path, file_names, sub_names
    files = []  # list of dicts: path, full_path

    def rec(d: Path, rel: str):
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name)
        except OSError as e:
            log(f'walk: cannot read {d}: {e}')
            return

        file_names, sub_names = [], []
        for e in entries:
            if e.name.startswith('.') and e.name != '.clang-format':
                continue
            if e.is_dir():
                if e.name in SKIP_DIRS:
                    log(f'walk: skip dir {rel + "/" if rel else ""}{e.name}')
                    continue
                sub_names.append(e.name + '/')
                sub_rel = f'{rel}/{e.name}' if rel else e.name
                log(f'walk: enter dir {sub_rel}')
                rec(e, sub_rel)
            elif e.is_file():
                file_names.append(e.name)
                if is_source_file(e.name):
                    if len(files) < max_files:
                        file_rel = f'{rel}/{e.name}' if rel else e.name
                        files.append({'path': file_rel, 'full': e})
                    else:
                        log(f'walk: max-files reached, skip {rel + "/" if rel else ""}{e.name}')
        dirs.append({'path': rel or '.', 'file_names': file_names, 'sub_names': sub_names})
        log(f'walk: done dir {rel or "."} ({len(file_names)} files, {len(sub_names)} subdirs)')

    rec(root, '')
    return dirs, files


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    argv = sys.argv[1:]
    if '-h' in argv or '--help' in argv:
        sys.stdout.write(USAGE)
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS)
    parser.add_argument('root', nargs='?', default='.')
    parser.add_argument('-q', '--query', default=DEFAULT_QUERY)
    parser.add_argument('--max-files', type=int, default=2000)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('-v', '--verbose', action='store_true')
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        sys.stderr.write('try: python examples/coderank.py --help\n')
        sys.exit(2)

    verbose = args.verbose

    def log(msg: str):
        if verbose:
            sys.stderr.write(f'[coderank] {msg}\n')
            sys.stderr.flush()

    root = Path(args.root).resolve()
    model_dir = Path(args.model).resolve()
    query = args.query
    max_files = args.max_files

    log(f'root={root}')
    log(f'model={model_dir}')
    log(f'query={query!r}')
    log(f'max-files={max_files}')

    # Model
    model_path = model_dir / 'model.onnx'
    log(f'loading model {model_path}')
    sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    input_names = [i.name for i in sess.get_inputs()]
    output_names = [o.name for o in sess.get_outputs()]
    log(f'loaded; inputs={input_names} outputs={output_names}')

    # Tokenizer
    tok_path = model_dir / 'tokenizer.json'
    log(f'loading tokenizer {tok_path}')
    tok = Tokenizer.from_file(str(tok_path))
    # Truncate to 512 (maxLen - 2 is handled by the model's special tokens normally;
    # we set explicit truncation/padding to match the JS script behaviour).
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=0, pad_token='[PAD]')
    log(f'tokenizer loaded, vocab={tok.get_vocab_size()}')

    def encode(text: str, label: str = '') -> np.ndarray:
        t0 = time.time()
        enc = tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        log(f'encode {label} tokens={ids.shape[1]}')
        feeds = {}
        if 'input_ids' in input_names:
            feeds['input_ids'] = ids
        if 'attention_mask' in input_names:
            feeds['attention_mask'] = mask
        if 'token_type_ids' in input_names:
            feeds['token_type_ids'] = np.zeros_like(ids)
        out = sess.run(['sentence_embedding'], feeds)
        vec = out[0][0].astype(np.float32)
        log(f'encode {label} done dims={vec.shape[0]} ({int((time.time() - t0) * 1000)}ms)')
        return vec

    # Walk
    log(f'walking {root}')
    dirs, files = walk_tree(root, max_files, log)
    log(f'walk complete: {len(dirs)} dirs, {len(files)} source files')

    # Directory vectors
    dir_vecs = []
    for d in dirs:
        parts = [f"Directory: {d['path']}"]
        if d['file_names']:
            parts.append('Files: ' + ', '.join(d['file_names']))
        if d['sub_names']:
            parts.append('Subdirs: ' + ', '.join(d['sub_names']))
        text = '\n'.join(parts)
        t0 = time.time()
        vec = encode(text, f"dir:{d['path']}")
        dir_vecs.append({'path': d['path'], 'vec': vec})
        log(f"[dir] {d['path']} {int((time.time() - t0) * 1000)}ms")

    # File vectors
    file_vecs = []
    for idx, f in enumerate(files):
        try:
            content = f['full'].read_text(encoding='utf-8', errors='replace')
        except OSError as e:
            log(f"read failed {f['path']}: {e}")
            content = ''
        content = content.replace('\r\n', '\n').replace('\r', '\n')
        text = f"File: {f['path']}\n{content[:2000]}"
        t0 = time.time()
        vec = encode(text, f"file:{f['path']}")
        file_vecs.append({'path': f['path'], 'vec': vec})
        log(f"[file] {idx + 1}/{len(files)} {f['path']} {int((time.time() - t0) * 1000)}ms")

    # Query
    t0 = time.time()
    query_vec = encode(query, 'query')
    log(f'query encoded in {int((time.time() - t0) * 1000)}ms')

    # Rank
    ranked = []
    for e in dir_vecs:
        ranked.append(('dir', e['path'], cosine(query_vec, e['vec']), e['vec']))
    for e in file_vecs:
        ranked.append(('file', e['path'], cosine(query_vec, e['vec']), e['vec']))
    ranked.sort(key=lambda x: x[2], reverse=True)

    print(f'Top 20 matches for query: {query}')
    for kind, path, sim, _ in ranked[:20]:
        print(f'  {sim:.4f}  [{kind}]  {path}')

    # Save index
    index = {
        'root': str(root),
        'query': query,
        'dims': int(query_vec.shape[0]),
        'queryVec': query_vec.tolist(),
        'dirs': [{'path': e['path'], 'vec': e['vec'].tolist()} for e in dir_vecs],
        'files': [{'path': e['path'], 'vec': e['vec'].tolist()} for e in file_vecs],
    }
    out_path = root / '.coderank-index.json'
    log(f'writing {out_path}')
    out_path.write_text(json.dumps(index), encoding='utf-8')
    log(f'wrote {out_path} ({out_path.stat().st_size / 1048576:.2f} MB)')


if __name__ == '__main__':
    main()
