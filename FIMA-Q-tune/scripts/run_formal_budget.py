"""Run the seed-3408 equal-budget DPLR experiment with a locked ReLU MR checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

import run_lsvit_controls as controls
from run_headwise_experiments import ROOT, dataset_path, gpu_lock, job_lock

sys.path.insert(0, str(ROOT))
from utils.formal_budget import BLOCKS, DEFAULT_SPREAD, NOMINAL_STEPS, PILOT_STEPS, VARIANTS, make_schedule


SEED = 3408
REFERENCE = ROOT / 'checkpoints/quant_result/20261111_194420_lsvit_mr_relu_seed3408_a4008f61fe80/method_result.json'
IMAGENET_HISTORY = ROOT / 'checkpoints/formal_budget/seed3408_04e16a79461f/summary.json'
SUN397_HISTORY = ROOT / 'checkpoints/formal_budget/seed3408_1265db1cae4a/summary.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_command(reference, data, mr_dir, fp, plan_file):
    cmd = [sys.executable, *reference['launch']['command']]
    for name in ('--lsvit-control', '--method-adaptation', '--fp-checkpoint'):
        if name in cmd:
            idx = cmd.index(name)
            del cmd[idx:idx + 2]
    for name, value in (('--dataset', data), ('--ls-mr-dir', mr_dir), ('--recon-iters', NOMINAL_STEPS), ('--k', 5)):
        cmd[cmd.index(name) + 1] = str(value)
    cmd.extend(('--optim-metric', 'fisher_dplr', '--formal-budget-plan', str(plan_file)))
    if fp is not None:
        cmd.extend(('--fp-checkpoint', str(fp)))
    return cmd


def build_plan(variant, common, uniform=None):
    plan = dict(common, variant=variant)
    if variant != 'uniform':
        plan.update(uniform_pilot_nmse={b: uniform['blocks'][b]['hard_nmse'] for b in BLOCKS},
                    uniform_calibrated_sha256=uniform['calibrated_sha256'],
                    uniform_probe_sha256=uniform['probe']['tensor_sha256'])
        if common.get('sun397_dir') or common.get('coco_dir'):
            plan['uniform_formal_calibration'] = uniform['formal_calibration']
    plan['budgets'] = make_schedule(variant, plan.get('uniform_pilot_nmse'), SEED,
                                    spread=plan.get('budget_spread', DEFAULT_SPREAD))
    return plan


def completed(tag, plan):
    pattern = f'*_formalbudget_{plan["variant"]}_seed{SEED}_{tag}/formal_budget_result.json'
    paths = sorted((ROOT / 'checkpoints/quant_result').glob(pattern))
    if not paths:
        return None
    path = paths[-1]
    result = read_json(path)
    rows = result['blocks']
    cfg = result['cfg']
    if (result['plan'] != plan or result['status'] != 'complete' or set(rows) != set(BLOCKS)
            or (cfg['optim_metric'], cfg['w_bit'], cfg['a_bit'], cfg['recon_iters'], cfg['k'])
            != ('fisher_dplr', 3, 3, NOMINAL_STEPS, 5)
            or {name: row['steps'] for name, row in rows.items()} != plan['budgets']
            or any(row['probe_step'] != PILOT_STEPS or not math.isfinite(row['hard_nmse']) for row in rows.values())
            or not all(math.isfinite(result['final'][name]) for name in ('top1', 'top5', 'loss'))):
        raise RuntimeError(f'Incomplete or inconsistent result: {path}')
    return dict(result, path=str(path))


def imagenet_history():
    summary = read_json(IMAGENET_HISTORY)
    common = summary['identity']
    tag = IMAGENET_HISTORY.parent.name.split('_', 1)[1]
    uniform = completed(tag, build_plan('uniform', common))
    if uniform is None or not summary['complete']:
        raise ValueError('The published local ImageNet reference must contain all three original arms')
    results = {'uniform': uniform}
    for name in ('residual', 'shuffled'):
        result = completed(tag, build_plan(name, common, uniform))
        if result is None:
            raise ValueError(f'Missing historical {name} result JSON')
        check_match(result, uniform)
        results[name] = result
    if any(result['final']['top1'] != summary['arms'][name]['top1'] for name, result in results.items()):
        raise ValueError('Historical result scores differ from their summary')
    return results


def check_match(result, uniform):
    if (result['cfg'] != uniform['cfg'] or result['probe'] != uniform['probe']
            or result['calibrated_sha256'] != uniform['calibrated_sha256']
            or result.get('formal_calibration') != uniform.get('formal_calibration')):
        raise RuntimeError('Budget arms do not match calibration or probe fingerprints')


def spread_history(common, dry_run):
    path = SUN397_HISTORY if common.get('sun397_dir') else IMAGENET_HISTORY
    history = read_json(path)
    original = history['identity']
    tag = path.parent.name.split('_', 1)[1]
    pair_keys = ('seed', 'dataset', 'sun397_dir', 'versions', 'fp_model_sha256',
                 'mr_weights_sha256', 'calibration_hashes')
    if not dry_run and any(common.get(key) != original.get(key) for key in pair_keys):
        raise ValueError('Budget tuning requires the original calibration paths, environment, and MR checkpoint')
    uniform = completed(tag, build_plan('uniform', original))
    if uniform is None:
        raise ValueError('Restore the original completed uniform result')
    residual = completed(tag, build_plan('residual', original, uniform))
    if residual is None:
        raise ValueError('Restore the original completed residual result')
    check_match(residual, uniform)
    for name, result in (('uniform', uniform), ('residual', residual)):
        if result['final']['top1'] != history['arms'][name]['top1']:
            raise ValueError(f'Historical {name} result differs from its summary')
    return tag, dict(uniform=uniform, original_residual=residual)


def summarize_spread(folder, tag, common, history):
    uniform = history['uniform']
    tuned = completed(tag, build_plan('residual', common, uniform))
    arms = dict(history)
    if tuned is not None:
        check_match(tuned, uniform)
        arms['tuned_residual'] = tuned
    rows = {}
    for name, result in arms.items():
        top1 = result['final']['top1']
        rows[name] = dict(top1=top1, delta_vs_uniform_pp=top1 - uniform['final']['top1'],
                          budgets=result['plan']['budgets'], path=result['path'],
                          reconstruction_seconds=result['reconstruction_seconds'])
        print(f'{name}: Top-1 {top1:.3f}%, delta {rows[name]["delta_vs_uniform_pp"]:+.3f} pp, '
              f'{result["reconstruction_seconds"] / 60:.1f} min', flush=True)
    delta = None
    if tuned is not None:
        delta = tuned['final']['top1'] - history['original_residual']['final']['top1']
        print(f'Tuned minus original residual: {delta:+.3f} pp', flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'summary.json'
    write_json(target, dict(identity=common, arms=rows, complete=tuned is not None,
                            tuned_vs_original_residual_pp=delta))
    print(f'Summary: {target}', flush=True)


def sun397_reference(common, dry_run):
    history = read_json(SUN397_HISTORY)
    original = history['identity']
    tag = SUN397_HISTORY.parent.name.split('_', 1)[1]
    uniform = completed(tag, build_plan('uniform', original))
    if uniform is None or uniform['final']['top1'] != history['arms']['uniform']['top1']:
        raise ValueError('Restore the original completed SUN397 uniform result and summary')
    pair_keys = ('seed', 'dataset', 'sun397_dir', 'versions', 'fp_model_sha256',
                 'mr_weights_sha256', 'calibration_hashes')
    if not dry_run and any(common[key] != original[key] for key in pair_keys):
        raise ValueError('Hybrid initialization requires the original SUN397 uniform environment and data paths')
    return dict(tag=tag, top1=uniform['final']['top1'],
                reconstruction_sha256=uniform['formal_calibration']['tensor_sha256'],
                probe_sha256=uniform['probe']['tensor_sha256'])


def summarize(folder, tag, common, history=None):
    uniform = history['uniform'] if history else completed(tag, build_plan('uniform', common))
    if uniform is None:
        print('No completed uniform arm yet', flush=True)
        return
    results = dict(history) if history else {'uniform': uniform}
    for variant in (('depth',) if history else VARIANTS[1:]):
        result = completed(tag, build_plan(variant, common, uniform))
        if result is not None:
            check_match(result, uniform)
            results[variant] = result
    rows = {}
    for name, result in results.items():
        rows[name] = dict(path=result['path'], top1=result['final']['top1'],
                          delta_vs_uniform_pp=result['final']['top1'] - uniform['final']['top1'],
                          transformer_updates=sum(result['plan']['budgets'].values()),
                          reconstruction_seconds=result['reconstruction_seconds'], blocks=result['blocks'])
        row = rows[name]
        print(f'{name}: Top-1 {row["top1"]:.3f}%, delta {row["delta_vs_uniform_pp"]:+.3f} pp, '
              f'{row["reconstruction_seconds"] / 60:.1f} min', flush=True)
    residual_delta = (rows['residual']['top1'] - rows['shuffled']['top1']
                      if 'residual' in rows and 'shuffled' in rows else None)
    if residual_delta is not None:
        print(f'Residual minus shuffled: {residual_delta:+.3f} pp', flush=True)
    depth_delta = (rows['residual']['top1'] - rows['depth']['top1']
                   if 'residual' in rows and 'depth' in rows else None)
    if depth_delta is not None:
        print(f'Residual minus depth: {depth_delta:+.3f} pp', flush=True)
    target = folder / 'summary.json'
    folder.mkdir(parents=True, exist_ok=True)
    comparisons = {}
    if common.get('sun397_reference'):
        required = {'uniform'}
        initial_delta = rows['uniform']['top1'] - common['sun397_reference']['top1']
        comparisons['hybrid_vs_sun397_uniform_pp'] = initial_delta
        print(f'Hybrid minus SUN397 uniform: {initial_delta:+.3f} pp', flush=True)
    elif common.get('coco_dir'):
        required = {'uniform', 'residual'}
    elif common.get('sun397_dir'):
        required = {'uniform', 'residual', 'depth'}
    else:
        required = set(VARIANTS)
    write_json(target, dict(arms=rows, complete=required <= rows.keys(), residual_vs_shuffled_pp=residual_delta,
                            residual_vs_depth_pp=depth_delta, identity=common,
                            reused_history=str(IMAGENET_HISTORY) if history else None,
                            uniform_calibrated_sha256=uniform['calibrated_sha256'], **comparisons))
    print(f'Summary: {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=(*VARIANTS, 'summary'), required=True)
    parser.add_argument('--dataset', default='../imagenet_fimaq')
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--sun397-dir', type=Path, help='Extracted SUN397 image tree for formal calibration only')
    calibration.add_argument('--coco-dir', type=Path, help='Extracted COCO val2017 images for formal calibration only')
    parser.add_argument('--imagenet-init', action='store_true',
                        help='Use ImageNet training images only for grid initialization, keeping SUN397 reconstruction')
    parser.add_argument('--budget-spread', type=int,
                        help='Steps above/below 10k for the residual arm, paired with the saved ImageNet or SUN397 runs')
    parser.add_argument('--fp-checkpoint', type=Path)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--gpu-slots', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.imagenet_init and (args.sun397_dir is None or args.variant not in ('uniform', 'summary')):
        parser.error('--imagenet-init requires --sun397-dir and --variant uniform or summary')
    if args.budget_spread is not None and (
            args.imagenet_init or args.coco_dir or args.variant not in ('residual', 'summary')
            or not 0 < args.budget_spread < NOMINAL_STEPS - PILOT_STEPS
            or args.budget_spread == DEFAULT_SPREAD):
        parser.error('--budget-spread tunes the saved ImageNet or SUN397 residual arm with a new valid spread')
    reference = read_json(REFERENCE)
    if (reference['status'], reference['args']['seed'], reference['mr_variant'], reference['after']['top1']) != (
            'complete', SEED, 'relu', 67.492):
        parser.error('Expected the original seed-3408 67.492% MR source record')
    mr_dir = ROOT / 'checkpoints/lsvit_controls/mr' / PurePosixPath(reference['args']['ls_mr_dir']).name
    weights = mr_dir / 'relu_mlp.pth'
    data = dataset_path(args.dataset)
    fp = controls.fp_checkpoint(args)
    versions = {}
    for package in ('torch', 'torchvision', 'timm', 'numpy'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    common = dict(seed=SEED, dataset=str(data), fp_checkpoint=str(fp) if fp else None,
                  fp_model_sha256=reference['fp_model_sha256'], mr_weights_sha256=reference['mr_weights_sha256'],
                  calibration_hashes=reference['calibration_hashes'], code_sha256=controls.code_fingerprint(),
                  runner_sha256=digest(Path(__file__)), versions=versions)
    if args.sun397_dir is not None:
        common['sun397_dir'] = str(dataset_path(args.sun397_dir))
    if args.coco_dir is not None:
        common['coco_dir'] = str(dataset_path(args.coco_dir))
    if args.imagenet_init:
        try:
            common['sun397_reference'] = sun397_reference(common, args.dry_run)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    external_dir = common.get('sun397_dir') or common.get('coco_dir')
    tuning = args.budget_spread is not None
    history = None
    if tuning:
        try:
            common['budget_reference'], history = spread_history(common, args.dry_run)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        common['budget_spread'] = args.budget_spread
    reuse_history = not tuning and external_dir is None and args.variant in ('depth', 'summary')
    if reuse_history:
        common['history'] = IMAGENET_HISTORY.parent.name
    tag = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()[:12]
    result_dir = 'formal_budget_tuning' if tuning else 'formal_budget'
    folder = ROOT / 'checkpoints' / result_dir / f'seed{SEED}_{tag}'
    plan_file = folder / f'{args.variant}.json'
    if args.dry_run:
        print(f'MR checkpoint: {weights} (present: {weights.is_file()})\nOutput: {folder}')
        if tuning:
            print(f'Tuned budget: {build_plan("residual", common, history["uniform"])["budgets"]}')
        if args.variant != 'summary':
            print(shlex.join(make_command(reference, data, mr_dir, fp, plan_file)))
        return
    if reuse_history:
        history = imagenet_history()
        original = history['uniform']['plan']
        if any(common[key] != original[key] for key in ('dataset', 'versions', 'seed', 'fp_model_sha256',
                                                       'mr_weights_sha256', 'calibration_hashes')):
            parser.error('Historical depth comparison needs the original ImageNet path and dependency versions')
    summarize_run = summarize_spread if tuning else summarize
    if args.variant == 'summary':
        summarize_run(folder, tag, common, history)
        return
    needs_train = external_dir is None or args.imagenet_init
    if not (data / 'val').is_dir() or (needs_train and not (data / 'train').is_dir()):
        parser.error(f'Missing the required ImageNet split(s) under {data}')
    if external_dir is not None and not Path(external_dir).is_dir():
        parser.error(f'Calibration image directory missing: {external_dir}')
    if not weights.is_file() or not (mr_dir / 'mr_screen.json').is_file():
        parser.error(f'Restore the original uniform MR weights and report in {mr_dir}')
    if digest(weights) != common['mr_weights_sha256']:
        parser.error(f'Original MR checkpoint hash does not match: {weights}')
    if fp is not None and not fp.is_file():
        parser.error(f'Floating-point checkpoint missing: {fp}')
    uniform = history['uniform'] if history else completed(tag, build_plan('uniform', common))
    if args.variant != 'uniform' and uniform is None:
        parser.error('Run the uniform DPLR baseline first to obtain all 12 hard-path pilot scores')
    plan = build_plan(args.variant, common, uniform)
    folder.mkdir(parents=True, exist_ok=True)
    name = f'formalbudget_{args.variant}_seed{SEED}_{tag}'
    with job_lock(name):
        if completed(tag, plan) is None:
            write_json(plan_file, plan)
            print(f'{args.variant}: {plan["budgets"]}', flush=True)
            with gpu_lock(args.gpu, args.gpu_slots) as uuid:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUBLAS_WORKSPACE_CONFIG=':4096:8',
                           FIMAQ_RUN_NAME=name, FIMAQ_CAPTURE_CALIBRATION_HASH='1')
                subprocess.run(make_command(reference, data, mr_dir, fp, plan_file), cwd=ROOT, env=env, check=True)
            if completed(tag, plan) is None:
                raise RuntimeError('Process exited without a completed budget result')
    with job_lock(f'formalbudget_summary_{tag}'):
        summarize_run(folder, tag, common, history)


if __name__ == '__main__':
    main()
