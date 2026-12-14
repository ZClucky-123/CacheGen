"""Assemble byte-checked historical launch trees into a new directory. Does not launch anything."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

from corpus import corpus

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GOLD = ROOT / 'results/mistral/larger/v3-larger-stable-20261025'
TABLE = ROOT / 'reports/mistral/20261213-energy-softk/evidence/centers.pt'
KEY = 'LMCache/lmcache/storage_backend/serde/cachegen_decoder.py'


def assemble(name, out):
    src = HERE / name
    dest = out / name
    dest.mkdir()
    manifest = (src / 'SHA256SUMS').read_bytes()
    files = {s[66:]: s[:64] for s in manifest.decode().splitlines()}
    versions = json.loads((src / 'versions.json').read_text(encoding='utf8'))
    for side in ['old', 'new']:
        paths = [s.split('/', 1)[1] for s in files if s.startswith(side + '/')]
        data = subprocess.check_output(['git', '-c', 'core.autocrlf=false', 'archive',
                                        '--format=tar', versions[side], '--', *paths], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(data)) as arc:
            for p in paths:
                target = dest / side / p
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(arc.extractfile(p).read())
    for rel in files:
        if '/' not in rel and rel != 'extra.json':
            path = {'metadata.json': GOLD / rel, 'selection.json': GOLD / rel,
                    'centers.pt': TABLE, 'tables.json': TABLE.parent / rel}.get(rel, src / rel)
            (dest / rel).write_bytes(path.read_bytes())
        if rel.startswith('joint/'):
            p = rel.split('/', 1)[1]
            content = (dest / 'new' / p).read_bytes()
            if p == KEY:
                content = content.replace(b'key = do_dequantize(key, self.key_bins,',
                    b"key = getattr(self, 'correct_key', do_dequantize)(key, self.key_bins,")
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(content)
    if name == 'phase1':
        corpus(dest)
    for rel, expected in files.items():
        if hashlib.sha256((dest / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Archive digest differs: ' + rel)
    (dest / 'SHA256SUMS').write_bytes(manifest)
    with tarfile.open(out / (name + '.tgz'), 'w:gz', compresslevel=5) as archive:
        archive.add(dest, arcname=name)
    print(name, len(files), 'files match archived SHA256SUMS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory outside the checkout')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        parser.error('Select a directory outside this checkout')
    output.mkdir(parents=True, exist_ok=False)
    for experiment in ('phase1', 'combined-ec'):
        assemble(experiment, output)
