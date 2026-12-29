#!/usr/bin/env python3
"""Prepare a config-only MOSS-Image SFT bundle; never download weights.

Usage: python prepare_moss_bundle.py /path/to/models/mossinfer/sft
Pass the resulting directory as moss-server load.params.model and supply all
three component file paths separately. Existing files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen, Request

BASE = 'https://modelscope.cn/models/OpenMOSS/MOSS-Image-SFT/resolve/master/'
FILES = {
 'text_encoder/config.json': (2813, 'b31ee18a242bcfcccbe740f825f6b1d3ae231b0655eeecb5de3e98d504b7d68c'),
 'tokenizer/chat_template.jinja': (7756, 'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'),
 'tokenizer/tokenizer.json': (19989325, '06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'),
 'tokenizer/tokenizer_config.json': (1123, 'bee8eba30f0eb4af73c0fe2cd06d0f89b657d7819941c438157ec42f7c80ea87'),
 'transformer/config.json': (240, '3291c3a1c7adc22b8182a0de25ca8ec97474d72715ce84adbab09cc0be24f666'),
 'vae/config.json': (838, 'cc77f3f0ce0357039c71018dc19edaa4fcceb0c2f7488fdc2b9c0580d6baafa1'),
}

def valid(data, size, digest):
 return len(data) == size and hashlib.sha256(data).hexdigest() == digest

def main():
 p = argparse.ArgumentParser(description=__doc__)
 p.add_argument('bundle', type=Path)
 args = p.parse_args()
 root = args.bundle
 for name, (size, digest) in FILES.items():
  dest = root.joinpath(*name.split('/'))
  if dest.exists():
   if not dest.is_file() or not valid(dest.read_bytes(), size, digest):
    raise RuntimeError(f'Existing file differs, not overwriting: {dest}')
   print(f'verified {dest}', flush=True)
   continue
  req = Request(BASE + name, headers={'User-Agent': 'MossBridge-bundle-prep/1'})
  with urlopen(req, timeout=90) as response:
   data = response.read(size + 1)
  if not valid(data, size, digest):
   raise RuntimeError(f'Size or SHA-256 mismatch: {name}; nothing written')
  if name.endswith('.json'):
   json.loads(data)
  dest.parent.mkdir(parents=True, exist_ok=True)
  try:
   with dest.open('xb') as out:
    out.write(data)
  except FileExistsError:
   if not valid(dest.read_bytes(), size, digest):
    raise RuntimeError(f'Concurrent conflicting file, not overwriting: {dest}')
  print(f'prepared {dest}', flush=True)
 print('Bundle prepared; all three external component files are still required.')

if __name__ == '__main__':
 main()
