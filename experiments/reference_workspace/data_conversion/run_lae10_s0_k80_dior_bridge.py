#!/usr/bin/env python3
"""Validate and run the fixed LAE-10% S0-K80 to DIOR bridge."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


EXPERIMENT_ID = 'BRIDGE-S0-K80-DIOR'
EXPECTED_BRANCH = 'feat/lae10-s0-k80-dior-bridge'
TRAINING_SEED = 123456
SOURCE_EXPERIMENT_ID = 'EVL-S0-K80'
SOURCE_TRAINING_SEED = 717089
SOURCE_COMMIT = 'aab9e1debfd5ca500d8f36fb5057d8199acbd7f9'
SOURCE_MANIFEST_SHA256 = (
    '5094487be383c9432c21f534a04eaf9cbf402ecfb64fd3c5686fa0ea756b6eca')
SOURCE_DVC_CACHE_SHA256 = (
    'ef7dba3ef7d45ca97b82b6527d76ffed785e07af02ebe3e8815a20d56151b2f4')
SOURCE_CHECKPOINT_SHA256 = (
    '7dd10432b175afe4561d9f1f6b70f2eca0772c8d8e9b9148f3f59d53598e220d')
CONFIG_RELATIVE = (
    'configs/lae_dino/pretrain_bridge/'
    'lae_dino_swin-t_finetune_DIOR_BRIDGE-S0-K80.py')
SOURCE_CHECKPOINT_RELATIVE = (
    'work_dirs/encoder_vlalign/EVL-S0-K80-seed717089/epoch_5.pth')
SOURCE_PROVENANCE_RELATIVE = (
    'work_dirs/encoder_vlalign/EVL-S0-K80-seed717089/'
    'encoder_vlalign_provenance.json')
PROVENANCE_FILENAME = 'pretrain_bridge_provenance.json'
DISABLED_MODULES = (
    'visual_language_alignment_cfg',
    'encoder_visual_language_alignment_cfg',
    'proposal_region_cycle_cfg',
    'semantic_region_enhancer_cfg',
    'scale_alignment_cfg',
    'decoder_query_enhancer_cfg',
)
ALLOWED_REINITIALIZED_KEYS = (
    'dn_query_generator.label_embedding.weight',
)


@dataclass(frozen=True)
class BridgeJob:
    experiment_id: str
    config_relative: str
    config_path: Path
    checkpoint_path: Path
    source_provenance_path: Path
    work_dir: Path
    command: Tuple[str, ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_job(repo_root: Path, gpus: int) -> BridgeJob:
    if gpus <= 0:
        raise ValueError('gpus must be positive.')
    runtime_root = repo_root / 'mmdetection_lae'
    config_path = runtime_root / CONFIG_RELATIVE
    checkpoint_path = repo_root / SOURCE_CHECKPOINT_RELATIVE
    source_provenance_path = repo_root / SOURCE_PROVENANCE_RELATIVE
    work_dir = (repo_root / 'work_dirs/pretrain_bridge' /
                f'{EXPERIMENT_ID}-seed{TRAINING_SEED}')
    cfg_options = (
        'resume=False',
        f'randomness.seed={TRAINING_SEED}',
        'randomness.diff_rank_seed=False',
        'randomness.deterministic=False',
        f'model.dynamic_vocab_cfg.random_seed={TRAINING_SEED}',
    )
    if gpus == 1:
        command = (
            sys.executable, 'tools/train.py', CONFIG_RELATIVE,
            '--work-dir', str(work_dir), '--cfg-options', *cfg_options)
    else:
        command = (
            'bash', 'tools/dist_train.sh', CONFIG_RELATIVE, str(gpus),
            '--work-dir', str(work_dir), '--cfg-options', *cfg_options)
    return BridgeJob(
        experiment_id=EXPERIMENT_ID,
        config_relative=CONFIG_RELATIVE,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        source_provenance_path=source_provenance_path,
        work_dir=work_dir,
        command=command)


def ensure_work_dir_available(work_dir: Path) -> None:
    if work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError(
            f'Refusing non-empty experiment work directory: {work_dir}')


def validate_branch(repo_root: Path, expected_branch: str) -> str:
    branch = subprocess.run(
        ['git', 'branch', '--show-current'], cwd=repo_root,
        check=True, capture_output=True, text=True).stdout.strip()
    if branch != expected_branch:
        raise RuntimeError(
            f'Expected branch {expected_branch!r}, current branch is '
            f'{branch!r}.')
    return branch


def validate_source_artifacts(
        checkpoint_path: Path,
        provenance_path: Path,
        expected_checkpoint_sha256: str = SOURCE_CHECKPOINT_SHA256,
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f'Source checkpoint not found: {checkpoint_path}')
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash != expected_checkpoint_sha256:
        raise ValueError(
            'Source checkpoint SHA-256 mismatch: '
            f'{checkpoint_hash} != {expected_checkpoint_sha256}')
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f'Source provenance not found: {provenance_path}')
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    if provenance.get('experiment_id') != SOURCE_EXPERIMENT_ID:
        raise ValueError('Unexpected source experiment ID.')
    if provenance.get('training_seed') != SOURCE_TRAINING_SEED:
        raise ValueError('Unexpected source training seed.')
    if provenance.get('git_commit') != SOURCE_COMMIT:
        raise ValueError('Unexpected source commit.')
    if provenance.get('manifest_payload_sha256') != SOURCE_MANIFEST_SHA256:
        raise ValueError('Unexpected source manifest payload SHA-256.')
    if provenance.get('dvc_cache', {}).get(
            'sha256') != SOURCE_DVC_CACHE_SHA256:
        raise ValueError('Unexpected source DVC cache SHA-256.')
    return {
        'checkpoint_sha256': checkpoint_hash,
        'checkpoint_size_bytes': checkpoint_path.stat().st_size,
        'provenance_path': str(provenance_path.resolve()),
        'provenance_sha256': sha256_file(provenance_path),
        'source_provenance': provenance,
    }


def validate_config(job: BridgeJob, checkpoint_path: Path):
    from mmengine.config import Config

    if not job.config_path.is_file():
        raise FileNotFoundError(f'Bridge config not found: {job.config_path}')
    config = Config.fromfile(str(job.config_path))
    _ = config.pretty_text
    if config.experiment_id != EXPERIMENT_ID:
        raise ValueError('Bridge experiment ID mismatch.')
    if Path(config.load_from).resolve() != checkpoint_path.resolve():
        raise ValueError('Bridge initialization checkpoint mismatch.')
    randomness = config.randomness
    if (int(randomness.seed) != TRAINING_SEED or randomness.diff_rank_seed or
            randomness.deterministic):
        raise ValueError('Bridge downstream randomness policy mismatch.')
    if int(config.train_cfg.max_epochs) != 32:
        raise ValueError('Bridge is not configured for 32 epochs.')
    dvc = config.model.dynamic_vocab_cfg
    fixed_dvc = (
        bool(dvc.enabled), int(dvc.max_vocab_size),
        float(dvc.semantic_hard_ratio), float(dvc.random_ratio),
        bool(dvc.use_semantic_hard), float(dvc.visual_hard_ratio),
        str(dvc.selection_scope), dvc.class_embedding_path,
        int(dvc.random_seed))
    if fixed_dvc != (True, 80, 0.7, 0.3, True, 0.0, 'batch', None,
                     TRAINING_SEED):
        raise ValueError('Bridge DVC-Sem-K80 policy mismatch.')
    for key in DISABLED_MODULES:
        if bool(config.model.get(key, {}).get('enabled', False)):
            raise ValueError(f'Bridge unexpectedly enables {key}.')
    if bool(config.model.get('peft_freeze_cfg', {}).get('enabled', False)):
        raise ValueError('Bridge unexpectedly enables PEFT freezing.')
    train_class_count = len(config.train_metainfo.classes)
    if int(config.model.bbox_head.num_classes) != train_class_count:
        raise ValueError('Bridge head and training metainfo class counts differ.')
    if len(config.val_metainfo.classes) != 20:
        raise ValueError('Bridge validation protocol is not DIOR-20.')
    custom_keys = config.optim_wrapper.paramwise_cfg.custom_keys
    if any(float(value.get('lr_mult', 1.0)) == 0.0
           for value in custom_keys.values()):
        raise ValueError('Bridge optimizer contains a zero learning-rate group.')
    return config


def prepare_checkpoint_state_dict(
        model_state: Mapping[str, Any],
        source_state: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    model_keys = set(model_state)
    source_keys = set(source_state)
    missing = tuple(sorted(model_keys - source_keys))
    unexpected = tuple(sorted(source_keys - model_keys))
    mismatched = tuple(sorted(
        key for key in model_keys & source_keys
        if tuple(model_state[key].shape) != tuple(source_state[key].shape)))
    if (missing or unexpected or
            set(mismatched) != set(ALLOWED_REINITIALIZED_KEYS)):
        raise ValueError(
            'Source checkpoint compatibility audit failed: '
            f'missing={missing[:5]}, unexpected={unexpected[:5]}, '
            f'mismatched={mismatched[:5]}.')
    filtered = {
        key: value for key, value in source_state.items()
        if key not in ALLOWED_REINITIALIZED_KEYS
    }
    return filtered, mismatched


def collect_model_audit(job: BridgeJob, runtime_root: Path) -> Dict[str, Any]:
    import torch
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    config = validate_config(job, job.checkpoint_path)
    previous = Path.cwd()
    try:
        os.chdir(runtime_root)
        register_all_modules(init_default_scope=True)
        model = MODELS.build(config.model)
        model.train()
        total_parameters = sum(parameter.numel()
                               for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad)
        frozen_names = tuple(
            name for name, parameter in model.named_parameters()
            if not parameter.requires_grad)
        if trainable_parameters != total_parameters or frozen_names:
            raise ValueError(
                'Bridge is not full tuning; frozen parameters include '
                f'{frozen_names[:5]}.')
        checkpoint = torch.load(str(job.checkpoint_path), map_location='cpu')
        state_dict = checkpoint.get('state_dict', checkpoint)
        state_dict = {
            re.sub(r'^module\.', '', key): value
            for key, value in state_dict.items()
        }
        state_dict, reinitialized = prepare_checkpoint_state_dict(
            model.state_dict(), state_dict)
        incompatible = model.load_state_dict(state_dict, strict=False)
        missing = tuple(incompatible.missing_keys)
        unexpected = tuple(incompatible.unexpected_keys)
        if (set(missing) != set(ALLOWED_REINITIALIZED_KEYS) or unexpected):
            raise ValueError(
                'Filtered source checkpoint is not compatible with the bridge '
                f'model: missing={missing[:5]}, unexpected={unexpected[:5]}.')
    finally:
        os.chdir(previous)
    del state_dict
    del checkpoint
    del model
    gc.collect()
    return {
        'total_parameters': total_parameters,
        'trainable_parameters': trainable_parameters,
        'frozen_parameter_names': list(frozen_names),
        'checkpoint_loaded': True,
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
        'reinitialized_keys': list(reinitialized),
    }


def worktree_snapshot_hash(repo_root: Path) -> str:
    digest = hashlib.sha256()
    digest.update(subprocess.run(
        ['git', 'diff', '--binary', 'HEAD'], cwd=repo_root,
        check=True, capture_output=True).stdout)
    status = subprocess.run(
        ['git', 'status', '--porcelain=v1'], cwd=repo_root,
        check=True, capture_output=True).stdout
    digest.update(status)
    untracked = subprocess.run(
        ['git', 'ls-files', '--others', '--exclude-standard'], cwd=repo_root,
        check=True, capture_output=True, text=True).stdout.splitlines()
    ignored_prefixes = ('.idea/', '.planning/', 'work_dirs/')
    for relative in sorted(untracked):
        if relative.startswith(ignored_prefixes):
            continue
        path = repo_root / relative
        if path.is_file():
            digest.update(relative.encode('utf-8'))
            digest.update(sha256_file(path).encode('ascii'))
    return digest.hexdigest()


def git_commit(repo_root: Path) -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=repo_root,
        check=True, capture_output=True, text=True).stdout.strip()


def environment_metadata() -> Dict[str, Any]:
    metadata = {
        'python': sys.version,
        'python_executable': sys.executable,
        'platform': platform.platform(),
    }
    try:
        import mmengine
        import torch
        metadata.update({
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'mmengine': mmengine.__version__,
        })
    except ImportError:
        pass
    return metadata


def write_provenance(
        job: BridgeJob,
        source: Mapping[str, Any],
        branch: str,
        snapshot_hash: str,
        commit: str,
        model_audit: Mapping[str, Any],
) -> None:
    job.work_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'experiment_id': EXPERIMENT_ID,
        'training_seed': TRAINING_SEED,
        'branch': branch,
        'git_commit': commit,
        'dirty_worktree_snapshot_sha256': snapshot_hash,
        'config_path': str(job.config_path),
        'config_sha256': sha256_file(job.config_path),
        'source_checkpoint_path': str(job.checkpoint_path),
        'source_checkpoint_sha256': source['checkpoint_sha256'],
        'source_checkpoint_size_bytes': source.get('checkpoint_size_bytes'),
        'source_provenance_path': source['provenance_path'],
        'source_provenance_sha256': source['provenance_sha256'],
        'source_provenance': source['source_provenance'],
        'command': list(job.command),
        'model_audit': dict(model_audit),
        'environment': environment_metadata(),
    }
    path = job.work_dir / PROVENANCE_FILENAME
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def run_command_with_log(command: Sequence[str], cwd: Path,
                         environment: Dict[str, str], log_path: Path) -> None:
    with log_path.open('w', encoding='utf-8') as log_stream:
        process = subprocess.Popen(
            list(command), cwd=cwd, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_stream.write(line)
            log_stream.flush()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, list(command))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--repo-root', type=Path, default=REPO_ROOT)
    parser.add_argument('--expected-branch', default=EXPECTED_BRANCH)
    parser.add_argument('--port', type=int, default=29501)
    parser.add_argument(
        '--run', action='store_true',
        help='Launch training after all checks. Default is a dry-run.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    job = build_job(repo_root, args.gpus)
    print('[preflight] validating branch and clean work directory...',
          flush=True)
    branch = validate_branch(repo_root, args.expected_branch)
    ensure_work_dir_available(job.work_dir)
    print('[preflight] validating source checkpoint and provenance...',
          flush=True)
    source = validate_source_artifacts(
        job.checkpoint_path, job.source_provenance_path)
    print('[preflight] validating fixed config and full-tuning checkpoint load...',
          flush=True)
    validate_config(job, job.checkpoint_path)
    model_audit = collect_model_audit(job, repo_root / 'mmdetection_lae')
    snapshot_hash = worktree_snapshot_hash(repo_root)
    commit = git_commit(repo_root)

    print(f'Experiment: {EXPERIMENT_ID}')
    print(f'Branch: {branch}')
    print(f'Commit: {commit}')
    print(f'Downstream seed: {TRAINING_SEED}')
    print(f'Worktree snapshot SHA-256: {snapshot_hash}')
    print(f'Source checkpoint SHA-256: {source["checkpoint_sha256"]}')
    print('Trainable parameters: '
          f'{model_audit["trainable_parameters"]}/'
          f'{model_audit["total_parameters"]}')
    print(f'[{EXPERIMENT_ID}] {shlex.join(job.command)}')

    if not args.run:
        print('Dry-run validation complete. Add --run to launch training.')
        return

    ensure_work_dir_available(job.work_dir)
    write_provenance(
        job, source, branch, snapshot_hash, commit, model_audit)
    environment = os.environ.copy()
    environment['PORT'] = str(args.port)
    print(f'[{EXPERIMENT_ID}] starting', flush=True)
    run_command_with_log(
        command=job.command,
        cwd=repo_root / 'mmdetection_lae',
        environment=environment,
        log_path=job.work_dir / 'launcher_console.log')
    print(f'[{EXPERIMENT_ID}] finished', flush=True)


if __name__ == '__main__':
    main()
