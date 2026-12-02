"""Audit and select hard-path DPLR endpoints in the fixed SUN397 experiment."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess

import run_formal_budget as base
from run_headwise_experiments import ROOT, dataset_path, gpu_lock, job_lock
from utils.suffix_probe import HOLDOUT, MIN_GAIN, MODES, PROTOCOL, SMOKE_STEPS, STEPS, choose_endpoint


def stage(common, mode, smoke):
    steps = SMOKE_STEPS if smoke else STEPS
    plan = base.build_plan('uniform', common)
    plan['suffix_endpoint'] = dict(mode=mode, protocol=PROTOCOL, smoke=smoke, steps=list(steps))
    tag = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    return tag, plan


def result_for(tag, plan, uniform):
    spec = plan['suffix_endpoint']
    if spec['smoke']:
        paths = sorted((ROOT / 'checkpoints/quant_result').glob(
            f'*_suffix_smoke_{spec["mode"]}_seed{base.SEED}_{tag}/suffix_smoke_result.json'))
        if not paths:
            return None
        result = dict(base.read_json(paths[-1]), path=str(paths[-1]))
    else:
        result = base.completed(tag, plan)
        if result is None:
            return None
    base.check_match(result, uniform)
    expected = {'blocks.0'} if spec['smoke'] else set(base.BLOCKS)
    if (result['status'] != 'complete' or result['plan'] != plan
            or set(result['suffix_blocks']) != expected):
        raise RuntimeError('Incomplete suffix endpoint result')
    splits = set(result['suffix_probe_metadata']['split_sizes'])
    if splits != {*HOLDOUT, 'sun_fit', 'imagenet_audit'}:
        raise RuntimeError('The suffix probe result is missing an expected data split')
    for row in result['suffix_blocks'].values():
        curve = row['trajectory']
        if ([point['step'] for point in curve] != spec['steps'] or any(
                set(point) != splits | {'step'} or any(not math.isfinite(point[key]) for key in splits)
                for point in curve)):
            raise RuntimeError('Incomplete suffix trajectory')
        endpoint = choose_endpoint(curve) if spec['mode'] == 'select' else spec['steps'][-1]
        if row['selected_step'] != endpoint:
            raise RuntimeError('Saved suffix endpoint does not match the selection rule')
    return result


def summarize(folder, common, uniform):
    baseline = uniform['final']['top1']
    rows = {'historical_uniform': dict(top1=baseline, path=uniform['path'])}
    audit_pattern = None
    probe_metadata = None
    for mode in MODES:
        tag, plan = stage(common, mode, False)
        result = result_for(tag, plan, uniform)
        if result is None:
            continue
        if probe_metadata is not None and result['suffix_probe_metadata'] != probe_metadata:
            raise RuntimeError('The two suffix arms used different probe inputs')
        probe_metadata = result['suffix_probe_metadata']
        top1 = result['final']['top1']
        selected = {name: row['selected_step'] for name, row in result['suffix_blocks'].items()}
        rows[mode] = dict(top1=top1, delta_vs_historical_pp=top1 - baseline, path=result['path'],
                          reconstruction_seconds=result['reconstruction_seconds'], selected=selected)
        print(f'{mode}: {top1:.3f}% ({top1 - baseline:+.3f} pp vs historical)', flush=True)
        if mode == 'audit':
            audit_pattern = []
            for name, row in result['suffix_blocks'].items():
                prior, final = row['trajectory'][-2:]
                if (final['sun_fit'] < prior['sun_fit'] and
                        final['imagenet_audit'] > prior['imagenet_audit'] * (1 + MIN_GAIN)):
                    audit_pattern.append(name)
            print(f'7k to 10k: SUN fit improved and ImageNet audit worsened by >1% in '
                  f'{len(audit_pattern)}/12 blocks', flush=True)
    delta = rows['select']['top1'] - rows['audit']['top1'] if set(MODES) <= rows.keys() else None
    if delta is not None:
        print(f'Select minus audit: {delta:+.3f} pp', flush=True)
    target = folder / 'summary.json'
    base.write_json(target, dict(identity=common, arms=rows, complete=delta is not None,
                                select_vs_audit_pp=delta, fit_down_audit_up_blocks=audit_pattern))
    print(f'Summary: {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=(*MODES, 'summary'), required=True)
    parser.add_argument('--dataset', default='../imagenet_fimaq')
    parser.add_argument('--sun397-dir', help='Defaults to the data path from the original SUN397 run')
    parser.add_argument('--fp-checkpoint', type=Path)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--gpu-slots', choices=(1, 2, 3), type=int, default=1)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    history = base.read_json(base.SUN397_HISTORY)
    original = history['identity']
    old_tag = base.SUN397_HISTORY.parent.name.split('_', 1)[1]
    uniform = base.completed(old_tag, base.build_plan('uniform', original))
    if uniform is None or uniform['final']['top1'] != history['arms']['uniform']['top1']:
        parser.error('Restore the original SUN397 uniform result')
    ref = base.read_json(base.REFERENCE)
    mr_dir = ROOT / 'checkpoints/lsvit_controls/mr' / PurePosixPath(ref['args']['ls_mr_dir']).name
    data = dataset_path(args.dataset)
    sun = dataset_path(args.sun397_dir or original['sun397_dir'])
    fp = base.controls.fp_checkpoint(args)
    common = dict(original, dataset=str(data), sun397_dir=str(sun),
                  fp_checkpoint=str(fp) if fp else None, code_sha256=base.controls.code_fingerprint(),
                  runner_sha256=base.digest(Path(__file__)), suffix_reference=old_tag,
                  uniform_calibrated_sha256=uniform['calibrated_sha256'],
                  uniform_probe_sha256=uniform['probe']['tensor_sha256'],
                  uniform_formal_calibration=uniform['formal_calibration'])
    tag = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT / 'checkpoints/suffix_endpoint' / f'seed{base.SEED}_{tag}'
    stages = (True,) if args.smoke_only else (True, False)
    if args.dry_run:
        for smoke in stages if args.arm != 'summary' else ():
            _, plan = stage(common, args.arm, smoke)
            cmd = base.make_command(ref, data, mr_dir, fp, folder / f'{args.arm}_{smoke}.json')
            print(plan['suffix_endpoint'], shlex.join(cmd), flush=True)
        return

    versions = {}
    for package in original['versions']:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    if str(data) != original['dataset'] or str(sun) != original['sun397_dir'] or versions != original['versions']:
        parser.error('Use the original SUN397 and ImageNet data paths and fimaq environment')
    folder.mkdir(parents=True, exist_ok=True)
    if args.arm != 'summary':
        weights = mr_dir / 'relu_mlp.pth'
        if (not all((data / name).is_dir() for name in ('train', 'val')) or not sun.is_dir()
                or not weights.is_file() or not (mr_dir / 'mr_screen.json').is_file()):
            parser.error('Restore ImageNet train/val, SUN397 images and the original ReLU MR checkpoint')
        if base.digest(weights) != original['mr_weights_sha256']:
            parser.error('The ReLU MR checkpoint differs from the original')
        for smoke in stages:
            run_tag, plan = stage(common, args.arm, smoke)
            name = (f'suffix_smoke_{args.arm}_seed{base.SEED}_{run_tag}' if smoke
                    else f'formalbudget_uniform_seed{base.SEED}_{run_tag}')
            plan_file = folder / f'{args.arm}_{"smoke" if smoke else "full"}.json'
            with job_lock(name):
                if result_for(run_tag, plan, uniform) is not None:
                    print(f'Reusing {name}', flush=True)
                    continue
                base.write_json(plan_file, plan)
                with gpu_lock(args.gpu, args.gpu_slots) as uuid:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUBLAS_WORKSPACE_CONFIG=':4096:8',
                               FIMAQ_RUN_NAME=name, FIMAQ_CAPTURE_CALIBRATION_HASH='1')
                    cmd = base.make_command(ref, data, mr_dir, fp, plan_file)
                    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
                if result_for(run_tag, plan, uniform) is None:
                    raise RuntimeError(f'No complete result for {name}')
    with job_lock(f'suffix_summary_{tag}'):
        summarize(folder, common, uniform)


if __name__ == '__main__':
    main()
