"""Compare clean-point and prefix-interval distillation on SUN397 → ImageNet."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
from typing import Optional

import run_formal_budget as base
from run_headwise_experiments import ROOT, dataset_path, gpu_lock, job_lock
from utils.interval_kd import BATCH_SIZE, EVERY, MODES, PROTOCOL, SAMPLES, WEIGHT


@dataclass
class Experiment:
    reference: dict
    uniform: dict
    common: dict
    mr_dir: Path
    fp: Optional[Path]
    folder: Path
    tag: str

    def plan(self, mode, smoke=False, checkpoint=None):
        plan = base.build_plan('uniform', self.common)
        plan.update(
            uniform_calibrated_sha256=self.uniform['calibrated_sha256'],
            uniform_probe_sha256=self.uniform['probe']['tensor_sha256'],
            uniform_formal_calibration=self.uniform['formal_calibration'],
            interval_kd=dict(protocol=PROTOCOL, mode=mode, smoke=smoke))
        if checkpoint is not None:
            plan['interval_kd'].update(checkpoint=str(checkpoint), checkpoint_sha256=base.digest(checkpoint))
        return plan

    def identity(self, plan):
        spec = plan['interval_kd']
        mode = spec['mode'] + ('-smoke' if spec['smoke'] else '')
        tag = f'{self.tag}-{mode}'
        return tag, f'formalbudget_uniform_seed{base.SEED}_{tag}'

    def command(self, plan, path):
        cmd = base.make_command(self.reference, self.common['dataset'], self.mr_dir, self.fp, path)
        if plan['interval_kd']['mode'] == 'diagnose':
            cmd.remove('--calibrate')
            cmd.remove('--optimize')
        if plan['interval_kd']['smoke'] or plan['interval_kd']['mode'] == 'diagnose':
            cmd.append('--skip-final-validation')
        return cmd


def experiment(args):
    history = base.read_json(base.SUN397_HISTORY)
    original = history['identity']
    history_tag = base.SUN397_HISTORY.parent.name.split('_', 1)[1]
    uniform = base.completed(history_tag, base.build_plan('uniform', original))
    if uniform is None or uniform['final']['top1'] != 54.094:
        raise ValueError('Restore the original SUN397 uniform result (54.094%) and summary JSON')
    reference = base.read_json(base.REFERENCE)
    mr_dir = ROOT / 'checkpoints/lsvit_controls/mr' / PurePosixPath(reference['args']['ls_mr_dir']).name
    fp = base.controls.fp_checkpoint(args)
    common = dict(original, dataset=str(dataset_path(args.dataset)), sun397_dir=str(dataset_path(args.sun397_dir)),
                  fp_checkpoint=str(fp) if fp else None, code_sha256=base.controls.code_fingerprint(),
                  runner_sha256=base.digest(Path(__file__)),
                  kd_code_sha256=base.digest(ROOT / 'utils/interval_kd.py'),
                  diagnostic_restore_sha256=base.digest(ROOT / 'scripts/endpoint_diagnosis_impl.py'),
                  auxiliary=dict(samples=SAMPLES, batch_size=BATCH_SIZE, every=EVERY, weight=WEIGHT))
    tag = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT / 'checkpoints/interval_kd' / f'seed{base.SEED}_{tag}'
    return Experiment(reference, uniform, common, mr_dir, fp, folder, tag)


def check_inputs(exp):
    for package, expected in exp.common['versions'].items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise ValueError(f'{package}: baseline used {expected}, current environment has {actual}')
    if not (Path(exp.common['dataset']) / 'val').is_dir():
        raise ValueError(f'Missing ImageNet val under {exp.common["dataset"]}')
    if not Path(exp.common['sun397_dir']).is_dir():
        raise ValueError(f'Missing SUN397 images: {exp.common["sun397_dir"]}')
    weights = exp.mr_dir / 'relu_mlp.pth'
    if not weights.is_file() or not (exp.mr_dir / 'mr_screen.json').is_file():
        raise ValueError(f'Restore the original MR weights and screen report in {exp.mr_dir}')
    if base.digest(weights) != exp.common['mr_weights_sha256']:
        raise ValueError(f'MR weight fingerprint differs from the original: {weights}')
    if exp.fp is not None and not exp.fp.is_file():
        raise ValueError(f'Floating-point checkpoint missing: {exp.fp}')


def result_for(exp, plan):
    tag, name = exp.identity(plan)
    spec = plan['interval_kd']
    if spec['mode'] == 'diagnose' or spec['smoke']:
        filename = 'interval_diagnosis.json' if spec['mode'] == 'diagnose' else 'interval_smoke_result.json'
        paths = sorted((ROOT / 'checkpoints/quant_result').glob(f'*_{name}/{filename}'))
        for path in reversed(paths):
            result = base.read_json(path)
            if result['plan'] == plan and result['status'] == 'complete':
                if spec['smoke']:
                    base.check_match(result, exp.uniform)
                return dict(result, path=str(path))
        return None
    result = base.completed(tag, plan)
    if result is not None:
        base.check_match(result, exp.uniform)
        kd = result.get('interval_kd_blocks', {})
        if set(kd) != set(base.BLOCKS) or any(
            row['calls'] != base.NOMINAL_STEPS // EVERY or not math.isfinite(row['mean_loss'])
            for row in kd.values()
        ):
            raise RuntimeError(f'Incomplete distillation record: {result["path"]}')
    return result


def launch(exp, args, plan, env):
    _, name = exp.identity(plan)
    plan_file = exp.folder / f'{name}.json'
    if args.dry_run:
        print(shlex.join(exp.command(plan, plan_file)))
        return None
    exp.folder.mkdir(parents=True, exist_ok=True)
    base.write_json(plan_file, plan)
    subprocess.run(exp.command(plan, plan_file), cwd=ROOT, env=dict(env, FIMAQ_RUN_NAME=name), check=True)
    result = result_for(exp, plan)
    if result is None:
        raise RuntimeError(f'Missing completed result for {name}')
    print(f'Result: {result["path"]}', flush=True)
    return result


def summarize(exp):
    score = exp.uniform['final']['top1']
    arms = dict(dplr=dict(top1=score, path=exp.uniform['path']))
    print(f'DPLR without KD: {score:.3f}%')
    for mode in MODES:
        result = result_for(exp, exp.plan(mode))
        if result is None:
            print(f'{mode}: pending')
            continue
        top1 = result['final']['top1']
        arms[mode] = dict(path=result['path'], top1=top1, delta_vs_dplr_pp=top1 - score,
                          transformer_updates=sum(result['plan']['budgets'].values()),
                          reconstruction_seconds=result['reconstruction_seconds'],
                          distillation_calls=sum(row['calls'] for row in result['interval_kd_blocks'].values()))
        print(f'{mode}: {top1:.3f}% ({top1 - score:+.3f} pp vs DPLR)')
    delta = None
    if all(mode in arms for mode in MODES):
        delta = arms['interval']['top1'] - arms['point']['top1']
        print(f'Interval minus point: {delta:+.3f} pp')
    exp.folder.mkdir(parents=True, exist_ok=True)
    path = exp.folder / 'summary.json'
    base.write_json(path, dict(arms=arms, complete=delta is not None, interval_minus_point_pp=delta,
                               identity=exp.common))
    print(f'Summary: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('diagnose', *MODES, 'summary'), required=True)
    parser.add_argument('--dataset', default='../imagenet_fimaq')
    parser.add_argument('--sun397-dir', default='../../SUN397_train_subset')
    parser.add_argument('--fp-checkpoint', type=Path)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--gpu-slots', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        exp = experiment(args)
        checkpoint = None
        if args.arm == 'diagnose':
            checkpoint = Path(exp.uniform['path']).with_name(PurePosixPath(exp.uniform['checkpoint']).name)
            if not args.dry_run and not checkpoint.is_file():
                raise ValueError(f'Diagnostic requires the original SUN397 uniform .pth: {checkpoint}')
        plan = exp.plan(args.arm, checkpoint=checkpoint if checkpoint and checkpoint.is_file() else None)
        if args.dry_run:
            print(f'Output folder: {exp.folder}')
            if checkpoint is not None:
                print(f'Diagnostic source: {checkpoint} (present: {checkpoint.is_file()})')
            if args.arm in MODES:
                launch(exp, args, exp.plan(args.arm, smoke=True), None)
            if args.arm != 'summary':
                launch(exp, args, plan, None)
            return
        if args.arm != 'summary':
            check_inputs(exp)
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError) as error:
        parser.error(str(error))

    if args.arm == 'summary':
        summarize(exp)
        return
    _, name = exp.identity(plan)
    with job_lock(name):
        result = result_for(exp, plan)
        if result is None:
            with gpu_lock(args.gpu, args.gpu_slots) as uuid:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUBLAS_WORKSPACE_CONFIG=':4096:8',
                           FIMAQ_CAPTURE_CALIBRATION_HASH='1')
                if args.arm in MODES:
                    smoke = exp.plan(args.arm, smoke=True)
                    if result_for(exp, smoke) is None:
                        launch(exp, args, smoke, env)
                result = launch(exp, args, plan, env)
        print(f'Completed {args.arm}: {result["path"]}', flush=True)
    if args.arm in MODES:
        with job_lock(f'interval_kd_summary_{exp.tag}'):
            summarize(exp)


if __name__ == '__main__':
    main()
