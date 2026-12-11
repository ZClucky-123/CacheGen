"""Measure the 4K Mistral case in commit order without switching worktrees."""
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from .codec_roundtrip import CONFIG, MODES
else:
    from codec_roundtrip import CONFIG, MODES

ROOT = Path(__file__).resolve().parents[1]
STEPS = [('baseline', '274ecfa'), ('A-1', '1910904'), ('A-2', 'a087e94'),
         ('B-3', '72d14cf'), ('B-6', '1480a54'), ('C', '9989ac9'),
         ('length checks', 'f7a7a52'), ('B-1', 'ce1b9ba')]
SNAPSHOT = Path('models--mistral-community--Mistral-7B-v0.2', 'snapshots',
                '80cf49b18de6354fd8a6d1e81c177dd830e05eea')


def preflight():
    errors = []
    hf_home = os.environ.get('HF_HOME')
    if not hf_home:
        errors.append('Set HF_HOME. The archived Engine requires it even when HF_HUB_CACHE is set.')
    else:
        snapshot = Path(os.environ.get('HF_HUB_CACHE', str(Path(hf_home) / 'hub'))) / SNAPSHOT
        if not snapshot.is_dir():
            errors.append(f'Missing Mistral model snapshot directory: {snapshot}')

    for name in ('torch', 'torchac', 'torchac_cuda'):
        try:
            module = import_module(name)
        except Exception as exc:
            reason = ' (required by the frozen reference in every step)' if name == 'torchac' else ''
            errors.append(f'Cannot import {name}{reason}: {exc}')
            continue
        if name == 'torch' and not module.cuda.is_available():
            errors.append('torch.cuda.is_available() is False. Use the CUDA-enabled server environment.')
    if errors:
        raise SystemExit('CacheGen server preflight failed:\n- ' + '\n- '.join(errors))


def resolve_revision(revision):
    return subprocess.check_output(['git', 'rev-parse', '--verify', f'{revision}^{{commit}}'],
                                   cwd=ROOT, text=True).strip()


def receive_timing_includes_frame_copy(commit, a1):
    result = subprocess.run(['git', 'merge-base', '--is-ancestor', a1, commit], cwd=ROOT)
    if result.returncode == 1:
        return True
    result.check_returncode()
    return False


def main():
    # Extension initialization can emit native build logs on stdout.
    subprocess.run([sys.executable, '-c', 'from wire_server_series import preflight; preflight()'],
                   cwd=ROOT / 'tools', stdout=sys.stderr, check=True)
    bandwidths = json.loads(CONFIG.read_text(encoding='utf8'))['ttft']['bandwidth_gbps']
    conditions = set(product(bandwidths, MODES))
    driver_sha = resolve_revision('HEAD')
    a1 = resolve_revision('1910904')
    steps = [(step, resolve_revision(revision)) for step, revision in STEPS]
    for step, commit in [*steps, ('HEAD', driver_sha)]:
        includes_copy = receive_timing_includes_frame_copy(commit, a1)
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'source.zip'
            subprocess.run(['git', 'archive', '--format=zip', '-o', str(archive), commit,
                            'experiments', 'mini_repro', 'LMCache/lmcache'], cwd=ROOT, check=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            command = [sys.executable, str(ROOT / 'tools/codec_roundtrip.py'),
                       '--mistral', '--sweep', '--source', folder]
            if step in ('B-1', 'HEAD'):
                command.append('--expect-shared-cdf')
            remaining = conditions.copy()
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as process:
                try:
                    for line in process.stdout:
                        if not line.startswith('{"bitwise_equal":'):
                            sys.stderr.write(line)
                            continue
                        row = json.loads(line)
                        remaining.remove((row['bandwidth'], row['mode']))
                        print(json.dumps(dict(step=step, commit=commit, driver_sha=driver_sha,
                                              receive_timing_includes_frame_copy=includes_copy, **row)), flush=True)
                except BaseException:
                    process.terminate()
                    raise
                if process.wait():
                    raise SystemExit(process.returncode)
            if remaining:
                raise RuntimeError(f'{step} did not emit all measurement conditions: {sorted(remaining)}')


if __name__ == '__main__':
    main()
