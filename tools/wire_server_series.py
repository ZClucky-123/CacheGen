"""Measure the 4K Mistral case in commit order without switching worktrees."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STEPS = [('baseline', '274ecfa'), ('A-1', '1910904'), ('A-2', 'a087e94'),
         ('B-3', '72d14cf'), ('B-6', '1480a54'), ('C', '9989ac9'),
         ('length checks', 'f7a7a52'), ('B-1', 'ce1b9ba')]


def main():
    for step, revision in STEPS:
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'source.zip'
            subprocess.run(['git', 'archive', '--format=zip', '-o', str(archive), revision,
                            'experiments', 'mini_repro', 'LMCache/lmcache'], cwd=ROOT, check=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            command = [sys.executable, str(ROOT / 'tools/codec_roundtrip.py'),
                       '--mistral', '--source', folder]
            result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
            if result.returncode:
                sys.stderr.write(result.stdout)
                raise SystemExit(result.returncode)
            row = json.loads(result.stdout.splitlines()[-1])
            print(json.dumps(dict(step=step, commit=revision, **row)), flush=True)


if __name__ == '__main__':
    main()
