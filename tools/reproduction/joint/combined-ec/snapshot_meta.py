from experiments.artifacts import *
def collect_metadata(repo, run, engine, cfg, identity, *, descriptor):
    import torch
    import torchac_cuda
    model_files = {p.name: sha256(p) for p in engine.snapshot.iterdir() if p.is_file()}
    # Copy all measured repository helpers with directory structure, not flattened basenames.
    for path in source_paths(repo):
        destination = run / 'source' / path.relative_to(repo)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    for role, name in cfg['data'].items():
        original = (repo / name).resolve()
        relative = original.relative_to(repo) if original.is_relative_to(repo) else Path('external-data') / f'{role}.jsonl'
        destination = run / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, destination)
    dependency_sources = {}
    import transformers.models.mistral.modeling_mistral as mistral
    import transformers.models.llama.modeling_llama as llama
    import transformers.cache_utils as cache_utils
    import fastchat.model.compression as compression
    import fastchat.model.model_adapter as model_adapter
    import transformers.modeling_attn_mask_utils as masks
    import transformers.modeling_utils as modeling
    import transformers.generation.utils as generation
    for module in (mistral, llama, cache_utils, compression, model_adapter, masks, modeling, generation):
        path = Path(module.__file__)
        dependency_sources[module.__name__] = sha256(path)
        destination = run / 'source/dependencies' / (module.__name__.replace('.', '/') + '.py')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    meta = {'protocol': cfg['protocol'], 'model': cfg['model'], 'model_files_sha256': model_files,
            'model_snapshot': str(engine.snapshot), 'tokenizer_class': type(engine.tokenizer).__name__,
            'runtime': runtime_identity(), 'identity': identity,
            'dependency_sources_sha256': dependency_sources, 'platform': platform.platform(),
            'git_head': None, 'snapshot_parent': descriptor['base_commit'],
            'snapshot': descriptor,
            'codec_binary': str(torchac_cuda.__file__),
            'nvcc': subprocess.check_output([str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc'), '--version'], text=True)}
    save(run/'source/driver.json',descriptor)
    (run / 'dependencies.txt').write_text(subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True))
    (run / 'hardware.txt').write_text(subprocess.check_output(['nvidia-smi', '-q'], text=True) + '\n' + Path('/proc/cpuinfo').read_text())
    save(run / 'metadata.json', meta)
    return meta


