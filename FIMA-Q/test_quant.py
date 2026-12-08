import os
import sys
import torch
from torch import nn
import numpy as np
from functools import partial
import argparse
import importlib
import timm
import copy
import time
import re
import shutil
import random
import json
import math
import hashlib
from pathlib import Path

import utils.datasets as mydatasets
from utils.calibrator import QuantCalibrator
from utils.block_recon import BlockReconstructor
from utils.wrap_net import wrap_modules_in_net, wrap_reparamed_modules_in_net
from utils.test_utils import *
from utils.orthogonal_vit import apply_headwise_hadamard
from datetime import datetime
import logging

while True:
    try:
        timestamp = datetime.now()
        formatted_timestamp = timestamp.strftime("%Y%m%d_%H%M%S")
        run_name = os.environ.get('FIMAQ_RUN_NAME', '').strip()
        run_name = re.sub(r'[^A-Za-z0-9._-]+', '_', run_name).strip('._-')
        folder_name = formatted_timestamp if not run_name else '{}_{}'.format(formatted_timestamp, run_name)
        project_dir = os.path.dirname(os.path.abspath(__file__))
        root_path = os.path.join(project_dir, 'checkpoints', 'quant_result', folder_name)
        os.makedirs(root_path)
        break
    except FileExistsError:
        time.sleep(1)
logging.basicConfig(level=logging.INFO,
                    format='%(message)s',
                    handlers=[
                        logging.FileHandler('{}/output.log'.format(root_path)),
                        logging.StreamHandler()
                    ])


import builtins
original_print = builtins.print
def custom_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    original_print(*args, **kwargs)
builtins.print = custom_print

def get_args_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", default="deit_small",
                        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large',
                                 'deit_tiny', 'deit_small', 'deit_base', 
                                 'swin_tiny', 'swin_small', 'swin_base', 'swin_base_384'],
                        help="model")
    parser.add_argument('--config', type=str, default="./configs/vit_config.py",
                        help="File path to import Config class from")
    parser.add_argument('--dataset', default="/dataset/imagenet/",
                        help='path to dataset')
    parser.add_argument("--calib-size", default=argparse.SUPPRESS,
                        type=int, help="size of calibration set")
    parser.add_argument("--optim-size", default=1024,
                        type=int, help="size of calibration set")
    parser.add_argument("--calib-batch-size", default=argparse.SUPPRESS,
                        type=int, help="batchsize of calibration set")
    parser.add_argument("--optim-batch-size", default=argparse.SUPPRESS,
                        type=int, help="batchsize of calibration set")
    parser.add_argument("--val-batch-size", default=200,
                        type=int, help="batchsize of validation set")
    parser.add_argument("--num-workers", default=8, type=int,
                        help="number of data loading workers (default: 8)")
    parser.add_argument("--device", default="cuda", type=str, help="device")

    calibrate_mode_group = parser.add_mutually_exclusive_group()
    calibrate_mode_group.add_argument('--calibrate', action='store_true', help="Calibrate the model")
    calibrate_mode_group.add_argument('--load-calibrate-checkpoint', type=str, default=None, help="Path to the calibrated checkpoint.")
    parser.add_argument('--test-calibrate-checkpoint', action='store_true', help='validate the calibrated checkpoint.')

    optimize_mode_group = parser.add_mutually_exclusive_group()
    optimize_mode_group.add_argument('--optimize', action='store_true', help="Optimize the model")
    optimize_mode_group.add_argument('--load-optimize-checkpoint', type=str, default=None, help="Path to the optimized checkpoint.")
    parser.add_argument('--test-optimize-checkpoint', action='store_true', help='validate the optimized checkpoint.')

    parser.add_argument("--print-freq", default=10,
                        type=int, help="print frequency")
    parser.add_argument("--seed", default=3407, type=int, help="seed")
    parser.add_argument('--w_bit', type=int, default=argparse.SUPPRESS, help='bit-precision of weights')
    parser.add_argument('--a_bit', type=int, default=argparse.SUPPRESS, help='bit-precision of activation')
    parser.add_argument("--calib-metric", type=str, default=argparse.SUPPRESS, choices=['mse', 'mae'], 
                        help='calibration metric')
    parser.add_argument("--optim-metric", type=str, default=argparse.SUPPRESS, choices=['fisher_brecq', 'fisher_lr', 'fisher_diag', 'fisher_dplr', 'forward_secant', 'robust_fisher', 'mse', 'mae'],
                        help='optimization metric')
    parser.add_argument('--optim-mode', type=str, default=argparse.SUPPRESS, choices=['qinp', 'rinp', 'qdrop'], 
                        help='`qinp`:use quanted input; `rinp`: use raw input; `qdrop` use qdrop input;')
    parser.add_argument('--drop-prob', type=float, default=argparse.SUPPRESS, 
                        help='dropping rate in qdrop. set `drop-prob = 1.0` if do not use qdrop.')
    parser.add_argument('--k', type=int, default=argparse.SUPPRESS, help='The rank of Fisher')
    parser.add_argument('--p1', type=float, default=argparse.SUPPRESS, help='The proportion of low rank')
    parser.add_argument('--p2', type=float, default=argparse.SUPPRESS, help='The proportion of diag')
    parser.add_argument('--robust-beta', type=float, default=argparse.SUPPRESS,
                        help='weight of smooth worst-group loss (0 = balanced ERM)')
    parser.add_argument('--robust-temperature', type=float, default=argparse.SUPPRESS,
                        help='temperature of smooth worst-group loss')
    parser.add_argument('--dis-mode', type=str, default=argparse.SUPPRESS, choices=['q','qf'],
                        help='the mode of getting gradient. `q`: use quantization; `qf` Take the first k times (default:Uniformly obtain k times);')
    parser.add_argument('--recon-iters', type=int, default=argparse.SUPPRESS,
                        help='fixed reconstruction iterations per block')
    parser.add_argument('--skip-final-validation', action='store_true',
                        help='skip calibration/test validation for a short integration smoke run')
    parser.add_argument('--headwise-hadamard', action='store_true',
                        help='apply fixed, function-preserving Hadamard rotations before quantization')
    parser.add_argument('--headwise-mode', choices=('all', 'qk', 'vo'), default='all',
                        help='rotation location; requires --headwise-hadamard for qk/vo')
    parser.add_argument('--qk-joint-variant', choices=('none', 'A', 'B', 'C'), default='none')
    parser.add_argument('--qk-joint-protocol', choices=('v2_integer_zp', 'v3_lowrank_gate'), default='v2_integer_zp')
    parser.add_argument('--qk-joint-steps', type=int, default=300)
    parser.add_argument('--qk-joint-batch-size', type=int, default=8)
    parser.add_argument('--qk-joint-holdout', type=int, default=128)
    parser.add_argument('--qk-joint-lr', type=float, default=0.003)
    parser.add_argument('--qk-joint-eval-every', type=int, default=50)
    parser.add_argument('--qk-joint-rotation-rank', type=int, default=0)
    parser.add_argument('--qk-joint-min-relative-kl', type=float, default=0.0)
    parser.add_argument('--qk-joint-reconstruction-loss', choices=('auto', 'mse', 'dplr'), default='auto',
                        help='pre-calibration block loss; original full reconstruction remains DPLR')
    parser.add_argument('--attention-relation', choices=('none', 'uniform', 'fisher', 'aligned'), default='none')
    parser.add_argument('--relation-protocol', choices=('relation_v1', 'relation_v2_alignment'), default='relation_v1')
    parser.add_argument('--relation-weight', type=float, default=0.1)
    parser.add_argument('--relation-queries', type=int, default=16)
    parser.add_argument('--relation-start', type=float, default=0.2)
    parser.add_argument('--relation-full', type=float, default=0.6)
    parser.add_argument('--probe-kd', choices=('none', 'uniform', 'reliable'), default='none')
    parser.add_argument('--probe-kd-protocol', choices=('semantic_probe_v1',), default='semantic_probe_v1')
    parser.add_argument('--probe-kd-weight', type=float, default=0.05)
    parser.add_argument('--probe-kd-temperature', type=float, default=2.0)
    parser.add_argument('--probe-kd-ridge', type=float, default=0.1)
    parser.add_argument('--probe-kd-holdout', type=int, default=128)
    parser.add_argument('--probe-kd-code-sha', default='unrecorded')
    parser.add_argument('--endpoint-task', choices=('none', 'rank10', 'hard-repair', 'qwt', 'soft-control', 'diagnose'), default='none')
    parser.add_argument('--endpoint-code-sha', default='unrecorded')
    parser.add_argument('--endpoint-mode', choices=('none', 'hard_scale', 'soft_extra', 'diagnose'), default='none')
    parser.add_argument('--endpoint-steps', type=int, default=2000)
    parser.add_argument('--endpoint-lr', type=float, default=0.001,
                        help='Adam LR for log activation-scale multipliers (hard repair only)')
    parser.add_argument('--endpoint-bound', type=float, default=1.2)
    parser.add_argument('--endpoint-holdout', type=int, default=128)
    parser.add_argument('--endpoint-batch-size', type=int, default=8)
    parser.add_argument('--endpoint-eval-every', type=int, default=200)
    parser.add_argument('--qwt', action='store_true')
    parser.add_argument('--qwt-samples', type=int, default=512)
    parser.add_argument('--qwt-batch-size', type=int, default=8)
    parser.add_argument('--qwt-ridge', type=float, default=0.0)
    parser.add_argument('--qwt-branch-dtype', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--qwt-solver-threads', type=int, default=4)
    parser.add_argument('--activation-codebook', choices=('none', 'softmax', 'gelu'), default='none')
    parser.add_argument('--method-adaptation', choices=('none', 'kd', 'adalog', 'erq', 'lsvit', 'qkcode', 'qkcode_kd'), default='none')
    parser.add_argument('--lsvit-control', choices=('c', 'plain', 'fixed', 'b', 'mix-equal', 'mix-adaptive'),
                        default='c', help='LS reconstruction recipe')
    parser.add_argument('--ls-pair-dir', help='Shared calibration and verification directory for paired LS')
    parser.add_argument('--ls-mr', choices=('none', 'screen', 'gelu', 'relu'), default='none')
    parser.add_argument('--ls-mr-dir', help='MLP reconstruction output or input directory')
    parser.add_argument('--ls-mr-steps', type=int, default=3000)
    parser.add_argument('--ls-mr-budget', choices=('uniform', 'residual', 'shuffled', 'depth', 'gain-uniform', 'gain'),
                        default='uniform')
    parser.add_argument('--formal-budget-plan', help='Locked DPLR step assignment from run_formal_budget.py')
    parser.add_argument('--token-weight', choices=('none', 'cls', 'gradient'), default='none',
                        help='Matched CLS or Fisher patch weighting for the DPLR token experiment')
    parser.add_argument('--token-weight-cls-scale', type=float, default=16.0,
                        help='Quadratic CLS weight relative to the average patch weight')
    parser.add_argument('--fp-checkpoint', help='Path to the floating-point model weights')
    parser.add_argument('--expected-fp-model-sha256', help='Require this floating-point tensor fingerprint')
    parser.add_argument('--adaptation-steps', type=int, default=500)
    return parser


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_cur_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_model(model, args, cfg, mode='calibrate', tag=''):
    assert mode in ['calibrate', 'optimize']
    if mode == 'calibrate':
        auto_name = '{}_w{}_a{}_calibsize_{}_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.calib_size, cfg.calib_metric)
    else:
        auto_name = '{}_w{}_a{}_optimsize_{}_{}{}{}_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.optim_size, cfg.optim_metric, 
            '' if cfg.optim_metric in ['mse', 'mae'] else '_dis_mode_' + cfg.dis_mode, 
            '' if cfg.optim_metric not in['fisher_lr', 'fisher_dplr', 'forward_secant', 'robust_fisher'] else '_rank_' + str(cfg.k),
            cfg.optim_mode)
    if tag:
        auto_name = auto_name[:-4] + '_' + tag + '.pth'
    save_path = os.path.join(root_path, auto_name)

    logging.info(f"Saving checkpoint to {save_path}")
    torch.save(model.state_dict(), save_path)
    return save_path


def load_model(model, args, device, mode='calibrate', strict=False):
    assert mode in ['calibrate', 'optimize']
    ckpt_path = args.load_calibrate_checkpoint if mode == 'calibrate' else args.load_optimize_checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if any(key.endswith('.adalog_q') for key in ckpt):
        from utils.method_adaptations import attach_method_quantizers
        attach_method_quantizers(model, ckpt)
    has_qwt = any('.qwt_weight' in key for key in ckpt)
    has_codebooks = any(key.endswith('.codebook') for key in ckpt)
    if getattr(args, 'activation_codebook', 'none') != 'none' and (has_qwt or has_codebooks):
        raise ValueError('Codebook fitting requires the original C-MSE checkpoint before compensation')
    if has_qwt:
        from utils.qwt_compensation import attach_saved_qwt
        attach_saved_qwt(model, ckpt)
    if has_codebooks:
        from utils.activation_codebook import attach_saved_codebooks
        attach_saved_codebooks(model, ckpt)
    for name, module in model.named_modules():
        if hasattr(module, 'mode'):
            module.calibrated = True
            module.mode = 'quant_forward'
        if isinstance(module, nn.Linear) and 'reduction' in name:
            module.bias = nn.Parameter(torch.zeros(module.out_features))
        quantizer_attrs = ['a_quantizer', 'w_quantizer', 'A_quantizer', 'B_quantizer']
        for attr in quantizer_attrs:
            quantizer = getattr(module, attr, None)
            if quantizer is not None and hasattr(quantizer, 'scale'):
                quantizer.inited = True
                ckpt_name = name + '.' + attr + '.scale'
                quantizer.scale.data = ckpt[ckpt_name].clone()
 
    result = model.load_state_dict(ckpt, strict=strict)
    logging.info(str(result))
    model.to(device)
    model.eval()
    return model

def main(args):
    pair_snapshot = None
    formal_budget = None
    if args.ls_pair_dir or args.ls_mr != 'none':
        from utils.lsvit_pair import calibration_hashes, read_snapshot, save_snapshot
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    if args.ls_mr != 'none':
        os.environ['FIMAQ_CAPTURE_CALIBRATION_HASH'] = '1'
    logging.info("{} - start the process.".format(get_cur_time()))
    logging.info("Experiment directory: {}".format(root_path))
    logging.info(str(args))

    dir_path = os.path.dirname(os.path.abspath(args.config))
    if dir_path not in sys.path:
        sys.path.append(dir_path)
    module_name = os.path.splitext(os.path.basename(args.config))[0]
    imported_module = importlib.import_module(module_name)
    Config = getattr(imported_module, 'Config')
    logging.info("Successfully imported Config class!")
        
    cfg = Config()
    cfg.calib_size = args.calib_size if hasattr(args, 'calib_size') else cfg.calib_size
    cfg.optim_size = args.optim_size if hasattr(args, 'optim_size') else cfg.optim_size
    cfg.calib_batch_size = args.calib_batch_size if hasattr(args, 'calib_batch_size') else cfg.calib_batch_size
    cfg.optim_batch_size = args.optim_batch_size if hasattr(args, 'optim_batch_size') else cfg.optim_batch_size
    cfg.calib_metric = args.calib_metric if hasattr(args, 'calib_metric') else cfg.calib_metric
    cfg.optim_metric = args.optim_metric if hasattr(args, 'optim_metric') else cfg.optim_metric
    cfg.optim_mode = args.optim_mode if hasattr(args, 'optim_mode') else cfg.optim_mode
    cfg.drop_prob = args.drop_prob if hasattr(args, 'drop_prob') else cfg.drop_prob
    cfg.w_bit = args.w_bit if hasattr(args, 'w_bit') else cfg.w_bit
    cfg.a_bit = args.a_bit if hasattr(args, 'a_bit') else cfg.a_bit
    cfg.k = args.k if hasattr(args, 'k') else cfg.k
    cfg.p1 = args.p1 if hasattr(args, 'p1') else cfg.p1
    cfg.p2 = args.p2 if hasattr(args, 'p2') else cfg.p2
    cfg.robust_beta = args.robust_beta if hasattr(args, 'robust_beta') else getattr(cfg, 'robust_beta', 0.5)
    cfg.robust_temperature = (args.robust_temperature if hasattr(args, 'robust_temperature')
                              else getattr(cfg, 'robust_temperature', 0.5))
    cfg.dis_mode = args.dis_mode if hasattr(args, 'dis_mode') else cfg.dis_mode
    cfg.recon_iters = args.recon_iters if hasattr(args, 'recon_iters') else getattr(cfg, 'recon_iters', 20000)
    if args.method_adaptation == 'lsvit':
        cfg.optim_metric = 'lsvit'
    token_smoke = False
    interval_spec = None
    if args.formal_budget_plan:
        from utils.formal_budget import validate_plan
        formal_plan = json.loads(Path(args.formal_budget_plan).read_text(encoding='utf-8'))
        validate_plan(formal_plan, seed=args.seed, steps=cfg.recon_iters, k=cfg.k)
        if formal_plan.get('sun397_dir') and formal_plan.get('coco_dir'):
            raise ValueError('The formal budget plan must use one calibration source')
        if (cfg.optim_metric, cfg.dis_mode, cfg.optim_mode, cfg.drop_prob) != ('fisher_dplr', 'q', 'qdrop', 0.5):
            raise ValueError('Formal budget requires DPLR with q refresh and QDrop 0.5')
        if 'token_weight' in formal_plan or args.token_weight != 'none':
            from utils.token_weight import PROTOCOL
            spec = formal_plan.get('token_weight', {})
            token_smoke = spec.get('smoke')
            if (args.token_weight == 'none' or type(token_smoke) is not bool
                    or spec != dict(mode=args.token_weight, cls_scale=args.token_weight_cls_scale,
                                    protocol=PROTOCOL, smoke=token_smoke)
                    or formal_plan['variant'] != 'uniform'
                    or formal_plan.get('sun397_dir') or formal_plan.get('coco_dir')):
                raise ValueError('Token weighting requires its matching uniform ImageNet DPLR plan')
        interval_spec = formal_plan.get('interval_kd')
        if interval_spec is not None:
            from utils.interval_kd import MODES, PROTOCOL
            mode = interval_spec.get('mode')
            smoke = interval_spec.get('smoke')
            diagnostic = mode == 'diagnose'
            if (mode not in (*MODES, 'diagnose') or interval_spec.get('protocol') != PROTOCOL
                    or type(smoke) is not bool or (diagnostic and smoke)
                    or formal_plan['variant'] != 'uniform' or not formal_plan.get('sun397_dir')
                    or formal_plan.get('sun397_reference') or args.token_weight != 'none'
                    or args.model != 'vit_small' or args.ls_mr != 'relu'
                    or not args.headwise_hadamard or args.headwise_mode != 'all'
                    or (args.optimize, args.calibrate) != (not diagnostic, not diagnostic)
                    or args.skip_final_validation != (diagnostic or smoke)):
                raise ValueError('Interval KD requires the locked uniform SUN397 DPLR experiment')
            if diagnostic and not interval_spec.get('checkpoint'):
                raise ValueError('Diagnostic requires the original completed SUN397 uniform checkpoint')
    for name, value in vars(cfg).items():
        logging.info(f"{name}: {value}")
        
    if args.device.startswith('cuda:'):
        gpu_id = args.device.split(':')[1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        args.device = 'cuda:0'
    device = torch.device(args.device)
    
    model_zoo = {
        'vit_tiny'  : 'vit_tiny_patch16_224',
        'vit_small' : 'vit_small_patch16_224',
        'vit_base'  : 'vit_base_patch16_224',
        'vit_large' : 'vit_large_patch16_224',

        'deit_tiny' : 'deit_tiny_patch16_224',
        'deit_small': 'deit_small_patch16_224',
        'deit_base' : 'deit_base_patch16_224',

        'swin_tiny' : 'swin_tiny_patch4_window7_224',
        'swin_small': 'swin_small_patch4_window7_224',
        'swin_base' : 'swin_base_patch4_window7_224',
        'swin_base_384': 'swin_base_patch4_window12_384',
    }

    seed_all(args.seed)
    logging.info('Python random seeded: %d', args.seed)
    
    logging.info('Building model ...')
    if args.fp_checkpoint:
        model = timm.create_model(model_zoo[args.model], checkpoint_path=args.fp_checkpoint)
    elif interval_spec:
        model = timm.create_model(model_zoo[args.model], pretrained=True)
    else:
        try:
            model = timm.create_model(model_zoo[args.model], checkpoint_path='./checkpoints/vit_raw/{}.bin'.format(model_zoo[args.model]))
        except:
            model = timm.create_model(model_zoo[args.model], pretrained=True)

    if args.endpoint_task != 'none' or args.method_adaptation != 'none' or args.expected_fp_model_sha256:
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            digest.update(name.encode('utf-8'))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        model_sha = digest.hexdigest()
        logging.info('Endpoint FP model SHA256: %s', model_sha)
        if args.expected_fp_model_sha256 and model_sha != args.expected_fp_model_sha256:
            raise ValueError(f'FP model SHA256 mismatch: expected {args.expected_fp_model_sha256}, got {model_sha}. '
                             'Use the original ViT-S weights with --fp-checkpoint.')
    else:
        model_sha = None
    model.to(device)
    model.eval()
    adaptation_teacher = None
    if args.method_adaptation in ('kd', 'adalog', 'erq', 'qkcode', 'qkcode_kd'):
        adaptation_teacher = copy.deepcopy(model).cpu().eval()
        adaptation_teacher.requires_grad_(False)
        if args.method_adaptation == 'erq':
            apply_headwise_hadamard(adaptation_teacher, verify=True, mode='all')
    codebook_teacher = None
    if args.activation_codebook != 'none':
        if cfg.w_bit != 3 or cfg.a_bit != 3:
            raise ValueError('Activation codebook experiments require W3A3')
        codebook_teacher = copy.deepcopy(model).cpu().eval()
    if args.headwise_hadamard:
        rotation_info = apply_headwise_hadamard(model, verify=True, mode=args.headwise_mode)
        logging.info("Applied head-wise Hadamard rotation: {}".format(rotation_info))
    qwt_teacher = copy.deepcopy(model).cpu().eval() if args.qwt and not args.load_optimize_checkpoint else None
    if qwt_teacher is not None:
        qwt_teacher.requires_grad_(False)
    endpoint_result = dict(task=args.endpoint_task, code_sha256=args.endpoint_code_sha,
                           fp_model_sha256=model_sha, args=vars(args), cfg=vars(cfg))
    if args.endpoint_task != 'none':
        endpoint_result['launch_identity'] = json.loads(os.environ.get('FIMAQ_ENDPOINT_IDENTITY', 'null'))
    data_path = args.dataset
    g = mydatasets.ViTImageNetLoaderGenerator(data_path, args.val_batch_size, args.num_workers, kwargs={"model":model})
    mr_calib_loader = mr_optim_loader = mr_weights_sha = None
    formal_calibration = None
    if args.ls_mr != 'none':
        from utils.lsvit_mr import load_mlp_reconstruction, screen_mlp_reconstruction
        if (cfg.w_bit, cfg.a_bit, cfg.calib_size, cfg.optim_size) != (3, 3, 128, 1024):
            raise ValueError('MR experiments use W3A3 and 128/1024 calibration images')
        external_root = (formal_plan.get('sun397_dir') or formal_plan.get('coco_dir')
                         if args.formal_budget_plan else None)
        if external_root:
            from utils.formal_budget import external_calibration_loaders
            source = 'coco_val2017' if formal_plan.get('coco_dir') else 'sun397'
            sun_reference = formal_plan.get('sun397_reference')
            if sun_reference:
                if source != 'sun397' or formal_plan['variant'] != 'uniform':
                    raise ValueError('Hybrid initialization requires the uniform SUN397 plan')
                seed_all(args.seed)
                imagenet_calib_loader = g.calib_loader(
                    num=cfg.calib_size, batch_size=cfg.calib_batch_size, seed=args.seed)
                initial_hashes = calibration_hashes(os.path.join(root_path, 'output.log'))
                if initial_hashes != formal_plan['calibration_hashes'][:1]:
                    raise RuntimeError('ImageNet initialization images differ from the in-domain reference')
            seed_all(args.seed)
            mr_calib_loader, mr_optim_loader, batches, formal_probe, formal_calibration = external_calibration_loaders(
                external_root, g, args.seed, cfg, source)
            if sun_reference:
                if (formal_calibration['tensor_sha256'] != sun_reference['reconstruction_sha256']
                        or formal_probe['tensor_sha256'] != sun_reference['probe_sha256']):
                    raise RuntimeError('SUN397 reconstruction images or probe differ from the uniform reference')
                mr_calib_loader = imagenet_calib_loader
                formal_calibration.update(initial_source='imagenet_train', initial_hashes=initial_hashes)
                logging.info('Hybrid initialization: %d original ImageNet train images', cfg.calib_size)
            # Reuse the already trained MR weights and verify their original ImageNet provenance.
            mr_data_hashes = formal_plan['calibration_hashes'][1:]
            logging.info('%s calibration: %d images, tensor SHA256 %s; disjoint probe SHA256 %s',
                         source, len(formal_calibration['paths']), formal_calibration['tensor_sha256'],
                         formal_probe['tensor_sha256'])
        else:
            if args.ls_mr != 'screen':
                seed_all(args.seed)
                mr_calib_loader = g.calib_loader(num=cfg.calib_size, batch_size=cfg.calib_batch_size, seed=args.seed)
            seed_all(args.seed)
            mr_optim_loader = g.calib_loader(num=cfg.optim_size, batch_size=cfg.optim_batch_size, seed=args.seed)
            mr_data_hashes = calibration_hashes(os.path.join(root_path, 'output.log'))[-1:]
        if [row[0] for row in mr_data_hashes] != ['1024']:
            raise RuntimeError('MR requires a fingerprint of the 1024 reconstruction images')
        if args.ls_mr == 'screen':
            report = screen_mlp_reconstruction(model, mr_optim_loader, args.ls_mr_dir, device,
                                               args.ls_mr_steps, args.seed, model_sha, mr_data_hashes,
                                               budget=args.ls_mr_budget, cfg=cfg,
                                               rotation='fixed' if args.headwise_hadamard else 'none')
            logging.info('MR holdout FP top-1 agreement: %.3f%%; mean A3 NMSE GELU %.6g / ReLU %.6g',
                         100 * report['fp_top1_agreement'], report['mean_gelu_a3_nmse'], report['mean_relu_a3_nmse'])
            return
        if args.ls_mr == 'relu':
            mr_weights_sha = load_mlp_reconstruction(model, args.ls_mr_dir, args.seed, args.ls_mr_steps,
                                                    model_sha, mr_data_hashes, budget=args.ls_mr_budget,
                                                    rotation='fixed' if args.headwise_hadamard else 'none')
        if args.formal_budget_plan:
            from utils.formal_budget import fresh_probe_batches
            if mr_weights_sha != formal_plan['mr_weights_sha256'] or model_sha != formal_plan['fp_model_sha256']:
                raise RuntimeError('Formal budget calibration or model fingerprint differs from the reference')
            if not external_root:
                formal_hashes = calibration_hashes(os.path.join(root_path, 'output.log'))
                if formal_hashes != formal_plan['calibration_hashes']:
                    raise RuntimeError('ImageNet calibration hashes differ from the reference')
                batches, formal_probe = fresh_probe_batches(g, Path(data_path).resolve(), args.seed, formal_hashes)
            elif ('uniform_formal_calibration' in formal_plan
                  and formal_plan['uniform_formal_calibration'] != formal_calibration):
                raise RuntimeError('External calibration differs from the uniform arm')
            formal_budget = dict(seed=args.seed, budgets=formal_plan['budgets'], probe_batches=batches)
            if token_smoke:
                from utils.token_weight import SMOKE_STEPS
                formal_budget['token_smoke_steps'] = SMOKE_STEPS
            if interval_spec:
                formal_budget['interval_kd'] = interval_spec
                if interval_spec['smoke']:
                    from utils.interval_kd import SMOKE_STEPS
                    formal_budget['interval_smoke_steps'] = SMOKE_STEPS
        seed_all(args.seed)

    if interval_spec and interval_spec['mode'] == 'diagnose':
        from scripts.endpoint_diagnosis_impl import restore_quantized_state
        from utils.interval_kd import diagnose
        from utils.lsvit_pair import write_json

        if formal_probe['tensor_sha256'] != formal_plan['uniform_probe_sha256']:
            raise RuntimeError('SUN397 diagnostic holdout differs from the baseline')
        student = wrap_modules_in_net(copy.deepcopy(model).cpu(), cfg, reparam=False)
        state = torch.load(interval_spec['checkpoint'], map_location='cpu', weights_only=True)
        student = restore_quantized_state(student, state).to(device)
        rows = diagnose(model, student, batches, device)
        write_json(Path(root_path) / 'interval_diagnosis.json', dict(
            status='complete', plan=formal_plan, probe=formal_probe, blocks=rows))
        for name, splits in rows.items():
            logging.info('KD diagnostic %s: %s', name, splits)
        return
    
    logging.info('Building validation dataloader ...')
    val_loader = g.val_loader()
    criterion = nn.CrossEntropyLoss().to(device)
   
    reparam = args.load_calibrate_checkpoint is None and args.load_optimize_checkpoint is None
    logging.info('Wraping quantiztion modules (reparam: {}) ...'.format(reparam))
    
    model = wrap_modules_in_net(model, cfg, reparam=reparam)
    model.to(device)
    model.eval()

    if not args.load_optimize_checkpoint:
        if args.load_calibrate_checkpoint:
            logging.info(f"Restoring checkpoint from '{args.load_calibrate_checkpoint}'")
            if args.ls_pair_dir:
                pair_snapshot = read_snapshot(args.ls_pair_dir, args.load_calibrate_checkpoint, model_sha, args.seed)
            model = load_model(model, args, device, mode='calibrate', strict=bool(args.ls_pair_dir))
            if args.test_calibrate_checkpoint:
                val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
        else:
            logging.info("{} - start {} guided calibration".format(get_cur_time(), cfg.calib_metric))
            calib_loader = (mr_calib_loader if mr_calib_loader is not None else
                            g.calib_loader(num=cfg.calib_size, batch_size=cfg.calib_batch_size, seed=args.seed))
            quant_calibrator = QuantCalibrator(model, calib_loader)
            quant_calibrator.batching_quant_calib()
            model = wrap_reparamed_modules_in_net(model)
            model.to(device)
            logging.info("{} - {} guided calibration finished.".format(get_cur_time(), cfg.calib_metric))
            checkpoint = save_model(model, args, cfg, mode='calibrate')
            if args.ls_pair_dir:
                save_snapshot(args.ls_pair_dir, checkpoint, model_sha,
                              calibration_hashes(os.path.join(root_path, 'output.log')), args.seed)
                logging.info('Shared LS calibration snapshot ready: %s', args.ls_pair_dir)
            if not args.skip_final_validation:
                logging.info('Validating after calibration ...')
                val_loss, val_prec1, val_prec5 = validate(
                    val_loader, model, criterion, print_freq=args.print_freq, device=device
                )

    if args.optimize:
        if formal_budget:
            from utils.lsvit_pair import fingerprint
            calibrated_sha = fingerprint(model.state_dict())
            if ('uniform_calibrated_sha256' in formal_plan and
                    (calibrated_sha != formal_plan['uniform_calibrated_sha256']
                     or formal_probe['tensor_sha256'] != formal_plan['uniform_probe_sha256'])):
                raise RuntimeError('Calibrated quantizers or probe images differ from the uniform run')
        logging.info('Building calibrator ...')
        if pair_snapshot or mr_optim_loader is not None:
            # Start both augmentation and reconstruction from the same RNG state.
            seed_all(args.seed)
        calib_loader = (mr_optim_loader if mr_optim_loader is not None else
                        g.calib_loader(num=cfg.optim_size, batch_size=cfg.optim_batch_size, seed=args.seed))
        logging.info("{} - start {} guided block reconstruction".format(get_cur_time(), cfg.optim_metric))
        qk_options = None
        if args.qk_joint_variant != 'none':
            if cfg.optim_metric not in ('fisher_dplr', 'lsvit'):
                raise ValueError('QK joint calibration requires fisher_dplr reconstruction')
            if not 0 < args.qk_joint_holdout < cfg.optim_size:
                raise ValueError('QK joint holdout must be between 1 and optim_size - 1')
            qk_options = dict(variant=args.qk_joint_variant, protocol=args.qk_joint_protocol,
                              reconstruction_loss=args.qk_joint_reconstruction_loss,
                              rotation_rank=args.qk_joint_rotation_rank,
                              min_relative_kl=args.qk_joint_min_relative_kl,
                              steps=args.qk_joint_steps,
                              batch_size=args.qk_joint_batch_size, holdout=args.qk_joint_holdout,
                              lr=args.qk_joint_lr, eval_every=args.qk_joint_eval_every, seed=args.seed)
        relation_options = None
        if args.attention_relation != 'none':
            if cfg.optim_metric != 'fisher_dplr':
                raise ValueError('Attention relations require fisher_dplr reconstruction')
            relation_options = dict(mode=args.attention_relation, weight=args.relation_weight,
                                    rows=args.relation_queries, start=args.relation_start,
                                    full=args.relation_full, protocol=args.relation_protocol)
        probe_options = None
        if args.probe_kd != 'none':
            probe_options = dict(mode=args.probe_kd, weight=args.probe_kd_weight,
                                 temperature=args.probe_kd_temperature, ridge=args.probe_kd_ridge,
                                 holdout=args.probe_kd_holdout, protocol=args.probe_kd_protocol)
        endpoint_options = None
        if args.endpoint_mode != 'none':
            endpoint_options = dict(mode=args.endpoint_mode, steps=args.endpoint_steps,
                lr=args.endpoint_lr, bound=args.endpoint_bound, holdout=args.endpoint_holdout,
                batch_size=args.endpoint_batch_size, eval_every=args.endpoint_eval_every, seed=args.seed)
        ls_mix_options = (dict(mode=args.lsvit_control, seed=args.seed)
                          if args.lsvit_control.startswith('mix-') else None)
        if pair_snapshot:
            ls_mix_options.update(pair_dir=args.ls_pair_dir, snapshot_sha256=pair_snapshot['checkpoint_sha256'],
                                  data_hashes=calibration_hashes(os.path.join(root_path, 'output.log')))
            if [row[0] for row in ls_mix_options['data_hashes']] != ['1024']:
                raise RuntimeError('Paired LS requires a fingerprint of the 1024 reconstruction images')
        block_reconstructor = BlockReconstructor(model, cfg.optim_batch_size, calib_loader,
            metric=cfg.optim_metric, temp=cfg.temp, k=cfg.k, dis_mode=cfg.dis_mode,
            p1=cfg.p1, p2=cfg.p2, iters=cfg.recon_iters,
            robust_beta=cfg.robust_beta, robust_temperature=cfg.robust_temperature,
            qk_joint_options=qk_options, attention_relation_options=relation_options,
            probe_kd_options=probe_options, endpoint_options=endpoint_options, ls_mix_options=ls_mix_options,
            formal_budget=formal_budget,
            token_weight_mode=args.token_weight, token_weight_cls_scale=args.token_weight_cls_scale)
        reconstruction_started = time.perf_counter()
        block_reconstructor.reconstruct_model(quant_act=True, mode=cfg.optim_mode, drop_prob=cfg.drop_prob, keep_gpu=cfg.keep_gpu)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        reconstruction_seconds = time.perf_counter() - reconstruction_started
        logging.info('Block reconstruction elapsed seconds: {:.3f}'.format(reconstruction_seconds))
        if token_smoke:
            from utils.lsvit_pair import write_json
            rows = block_reconstructor.token_weight_results
            if set(rows) != {'blocks.0'}:
                raise RuntimeError('The smoke test did not exercise the first ViT block')
            write_json(Path(root_path) / 'token_smoke_result.json', dict(
                status='complete', plan=formal_plan, cfg=vars(cfg), probe=formal_probe,
                calibrated_sha256=calibrated_sha, token_weight_blocks=rows,
                reconstruction_seconds=reconstruction_seconds))
            logging.info('Token smoke passed for %s', args.token_weight)
            return
        if interval_spec and interval_spec['smoke']:
            from utils.lsvit_pair import write_json

            rows = block_reconstructor.interval_kd_results
            if set(rows) != {'blocks.0'} or rows['blocks.0']['calls'] != 1:
                raise RuntimeError('Interval KD smoke did not exercise the first ViT block')
            write_json(Path(root_path) / 'interval_smoke_result.json', dict(
                status='complete', plan=formal_plan, cfg=vars(cfg), probe=formal_probe,
                formal_calibration=formal_calibration, calibrated_sha256=calibrated_sha, blocks=rows))
            logging.info('KD smoke passed for %s', interval_spec['mode'])
            return
        logging.info("{} - {} guided block reconstruction finished.".format(get_cur_time(), cfg.optim_metric))
        if qk_options:
            endpoint_result['qk_blocks'] = block_reconstructor.qk_joint_results
            with open(os.path.join(root_path, 'qk_joint.json'), 'w', encoding='utf-8') as handle:
                json.dump(dict(options=qk_options, blocks=block_reconstructor.qk_joint_results), handle, indent=2)
        if relation_options:
            with open(os.path.join(root_path, 'attention_relation.json'), 'w', encoding='utf-8') as handle:
                json.dump(dict(options=relation_options, blocks=block_reconstructor.attention_relation_results), handle, indent=2)
        if probe_options:
            with open(os.path.join(root_path, 'probe_kd.json'), 'w', encoding='utf-8') as handle:
                json.dump(dict(options=probe_options, blocks=block_reconstructor.probe_kd_results), handle, indent=2)
        if endpoint_options:
            endpoint_result['endpoint'] = dict(options=endpoint_options, blocks=block_reconstructor.endpoint_results)
            with open(os.path.join(root_path, 'endpoint_blocks.json'), 'w', encoding='utf-8') as handle:
                json.dump(endpoint_result['endpoint'], handle, indent=2)
        endpoint_result['baseline_checkpoint'] = save_model(
            model, args, cfg, mode='optimize', tag='relu_mr' if args.ls_mr == 'relu' else '')
    if args.load_optimize_checkpoint:
        logging.info('Building calibrator ...')
        calib_loader = g.calib_loader(num=cfg.optim_size, batch_size=cfg.optim_batch_size, seed=args.seed)
        model = load_model(model, args, device, mode='optimize')
    if (args.optimize or args.test_optimize_checkpoint) and not args.skip_final_validation:
        if formal_calibration is None:
            logging.info('Validating on calibration set after block reconstruction ...')
            val_loss, val_prec1, val_prec5 = validate(calib_loader, model, criterion, print_freq=args.print_freq, device=device)
        logging.info('Validating on test set after block reconstruction ...')
        val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
        endpoint_result['final'] = dict(top1=float(val_prec1), top5=float(val_prec5), loss=float(val_loss))
    if args.method_adaptation in ('kd', 'adalog', 'erq', 'qkcode', 'qkcode_kd'):
        from utils.method_adaptations import adapt_model
        before = dict(endpoint_result['final'])
        report = adapt_model(model, adaptation_teacher, calib_loader, args.method_adaptation, args.adaptation_steps)
        del adaptation_teacher
        report['before'] = before
        report['checkpoint_before'] = args.load_optimize_checkpoint
        logging.info('Validating after method adaptation ...')
        val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
        report['after'] = dict(top1=float(val_prec1), top5=float(val_prec5), loss=float(val_loss))
        report['top1_delta_pp'] = report['after']['top1'] - before['top1']
        report['checkpoint_after'] = save_model(model, args, cfg, mode='optimize', tag=args.method_adaptation)
        report['launch'] = json.loads(os.environ.get('FIMAQ_METHOD_LAUNCH', '{}'))
        logging.info('Method adaptation result: %s', json.dumps(report))
    elif args.method_adaptation == 'lsvit':
        report = dict(method=('lsvit_C_mse_streaming_damped' if args.lsvit_control == 'c'
                              else 'lsvit_' + args.lsvit_control + '_streaming_damped'),
                      control=args.lsvit_control, args=vars(args), cfg=vars(cfg),
                      checkpoint_after=endpoint_result['baseline_checkpoint'],
                      after=endpoint_result['final'],
                      qk_blocks=block_reconstructor.qk_joint_results,
                      launch=json.loads(os.environ.get('FIMAQ_METHOD_LAUNCH', '{}')))
        if args.lsvit_control.startswith('mix-'):
            report['ls_mix_blocks'] = block_reconstructor.ls_mix_results
        if args.ls_mr != 'none':
            report['mr_variant'] = args.ls_mr
            report['mr_weights_sha256'] = mr_weights_sha
    if args.method_adaptation != 'none':
        report['fp_model_sha256'] = model_sha
        report['calibration_hashes'] = re.findall(
            r'Calibration cache: count=(\d+) sample_sha256=([a-f0-9]+) tensor_sha256=([a-f0-9]+)',
            open(os.path.join(root_path, 'output.log'), encoding='utf-8').read())
        if pair_snapshot:
            report['calibration_hashes'] = pair_snapshot['calibration_hashes'] + report['calibration_hashes']
            report['pair_start'] = block_reconstructor.ls_mix_results[0]['pair_start']
        report['status'] = 'complete'
        with open(os.path.join(root_path, 'method_result.json.tmp'), 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2)
        os.replace(os.path.join(root_path, 'method_result.json.tmp'), os.path.join(root_path, 'method_result.json'))
    if codebook_teacher is not None:
        from utils.activation_codebook import fit_activation_codebooks
        report = fit_activation_codebooks(model, codebook_teacher, calib_loader, args.activation_codebook)
        del codebook_teacher
        report['checkpoint_before'] = args.load_optimize_checkpoint
        report['before'] = endpoint_result['final']
        logging.info('Validating on test set after activation codebook fitting ...')
        val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
        report['after'] = dict(top1=float(val_prec1), top5=float(val_prec5), loss=float(val_loss))
        report['top1_delta_pp'] = report['after']['top1'] - report['before']['top1']
        report['checkpoint_after'] = save_model(model, args, cfg, mode='optimize', tag=args.activation_codebook + '_codebook')
        path = os.path.join(root_path, 'activation_codebook_result.json')
        with open(path + '.tmp', 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2)
        os.replace(path + '.tmp', path)
        logging.info('Activation codebook paired Top-1 delta: %+.3f pp', report['top1_delta_pp'])
    if args.qwt and not args.load_optimize_checkpoint:
        from utils.qwt_compensation import fit_qwt
        endpoint_result['before_qwt'] = endpoint_result.get('final')
        logging.info('Starting QwT compensation on the frozen reconstructed model ...')
        qwt_report = fit_qwt(model, qwt_teacher, calib_loader, samples=args.qwt_samples,
            batch_size=args.qwt_batch_size, ridge=args.qwt_ridge,
            branch_dtype=args.qwt_branch_dtype, solver_threads=args.qwt_solver_threads)
        endpoint_result['qwt'] = qwt_report
        with open(os.path.join(root_path, 'qwt.json'), 'w', encoding='utf-8') as handle:
            json.dump(qwt_report, handle, indent=2)
        del qwt_teacher
        endpoint_result['qwt_checkpoint'] = save_model(model, args, cfg, mode='optimize', tag='qwt')
        if not args.skip_final_validation:
            logging.info('Validating on test set after QwT compensation ...')
            val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
            endpoint_result['final'] = dict(top1=float(val_prec1), top5=float(val_prec5), loss=float(val_loss))
            logging.info('QwT paired Top-1 delta: %+.3f pp',
                         endpoint_result['final']['top1'] - endpoint_result['before_qwt']['top1'])
    logging.info("{} - finished the process.".format(get_cur_time()))
    for handler in logging.getLogger().handlers:
        handler.flush()
    logs_dir = os.path.join(project_dir, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    shutil.copy2(
        os.path.join(root_path, 'output.log'),
        os.path.join(logs_dir, os.path.basename(root_path) + '.log')
    )
    if formal_budget:
        from utils.lsvit_pair import write_json
        rows = block_reconstructor.formal_budget_results
        if {name: row['steps'] for name, row in rows.items()} != formal_plan['budgets']:
            raise RuntimeError('Formal budget results do not account for all planned Transformer updates')
        write_json(Path(root_path) / 'formal_budget_result.json', dict(
            status='complete', plan=formal_plan, cfg=vars(cfg), probe=formal_probe, blocks=rows,
            final=endpoint_result['final'], checkpoint=endpoint_result['baseline_checkpoint'],
            calibrated_sha256=calibrated_sha,
            **({'formal_calibration': formal_calibration} if formal_calibration is not None else {}),
            **({'token_weight_blocks': block_reconstructor.token_weight_results}
               if args.token_weight != 'none' else {}),
            **({'interval_kd_blocks': block_reconstructor.interval_kd_results} if interval_spec else {}),
            reconstruction_seconds=reconstruction_seconds))
    if args.endpoint_task != 'none':
        endpoint_result['status'] = 'smoke_complete' if args.skip_final_validation else 'complete'
        endpoint_result['run_id'] = os.path.basename(root_path)
        endpoint_result['calibration_hashes'] = re.findall(
            r'Calibration cache: count=(\d+) sample_sha256=([a-f0-9]+) tensor_sha256=([a-f0-9]+)',
            open(os.path.join(root_path, 'output.log'), encoding='utf-8').read())
        target = os.path.join(root_path, 'endpoint_result.json')
        with open(target + '.tmp', 'w', encoding='utf-8') as handle:
            json.dump(endpoint_result, handle, indent=2)
        os.replace(target + '.tmp', target)
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    args = parser.parse_args()
    from utils.lsvit_protocol import validate_lsvit_control
    try:
        validate_lsvit_control(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.method_adaptation != 'none':
        if args.model != 'vit_small' or args.skip_final_validation or args.activation_codebook != 'none':
            parser.error('Method adaptations require ViT-S and complete validation')
        if args.adaptation_steps < 1 or args.optim_size != 1024:
            parser.error('Method adaptations require positive steps and 1024 calibration images')
        if args.method_adaptation != 'lsvit' and (
                not args.load_optimize_checkpoint or not args.test_optimize_checkpoint):
            parser.error('KD/AdaLog/ERQ require an optimized C-MSE checkpoint and paired validation')
    if args.activation_codebook != 'none' and (
            args.model != 'vit_small' or not args.load_optimize_checkpoint or not args.test_optimize_checkpoint
            or args.skip_final_validation or args.optim_size != 128 or args.endpoint_task != 'none'):
        parser.error('Activation codebook fitting requires ViT-S, an optimized checkpoint, full validation, and --optim-size 128')
    if args.endpoint_mode != 'none' or args.qwt or args.endpoint_task != 'none':
        if args.endpoint_task == 'none' or args.endpoint_code_sha == 'unrecorded':
            parser.error('Endpoint experiments require a task and source fingerprint; use run_endpoint_experiments.py')
        if not args.optimize or args.load_calibrate_checkpoint or args.load_optimize_checkpoint:
            parser.error('Endpoint experiments currently start from fresh C-MSE reconstruction')
        if args.qk_joint_variant != 'C' or args.qk_joint_reconstruction_loss != 'mse':
            parser.error('Endpoint experiments require C-MSE pre-calibration')
        if args.probe_kd != 'none' or args.attention_relation != 'none':
            parser.error('Endpoint experiments exclude KD and attention auxiliary losses')
        if min(args.endpoint_steps, args.endpoint_holdout, args.endpoint_batch_size,
               args.endpoint_eval_every, args.qwt_samples, args.qwt_batch_size, args.qwt_solver_threads) < 1:
            parser.error('Endpoint sizes and steps must be positive')
        if not 0 < args.endpoint_holdout < args.optim_size or (args.qwt and args.qwt_samples > args.optim_size):
            parser.error('Endpoint holdout/QwT samples exceed calibration size')
        if not math.isfinite(args.endpoint_lr) or args.endpoint_lr <= 0 or not math.isfinite(args.endpoint_bound) or args.endpoint_bound <= 1:
            parser.error('Repair LR must be positive and scale bound > 1')
        if not math.isfinite(args.qwt_ridge) or args.qwt_ridge < 0:
            parser.error('QwT ridge must be finite and nonnegative')
    if args.probe_kd != 'none':
        if args.qk_joint_variant not in ('B', 'C') or args.attention_relation != 'none':
            parser.error('Probe KD requires the B/C QK reconstruction path without attention relations')
        if args.model not in ('vit_small', 'vit_base', 'deit_small', 'deit_base', 'deit_tiny', 'vit_tiny'):
            parser.error('Probe KD requires ViT/DeiT CLS-token models')
        if not all(math.isfinite(x) and x > 0 for x in
                   (args.probe_kd_weight, args.probe_kd_temperature, args.probe_kd_ridge)):
            parser.error('Probe KD weight, temperature and ridge must be finite and positive')
        if not 0 < args.probe_kd_holdout < args.optim_size:
            parser.error('Probe KD holdout must be smaller than optim-size')
    if args.headwise_mode != 'all' and not args.headwise_hadamard:
        parser.error('--headwise-mode qk/vo requires --headwise-hadamard')
    if args.token_weight != 'none':
        if (args.model != 'vit_small' or args.ls_mr != 'relu' or not args.formal_budget_plan
                or not args.optimize or not args.calibrate):
            parser.error('Token weighting uses the locked ViT-S ReLU MR calibration and DPLR plan')
        if not math.isfinite(args.token_weight_cls_scale) or args.token_weight_cls_scale < 1:
            parser.error('--token-weight-cls-scale must be finite and at least one')
    if args.qk_joint_variant != 'none':
        if not args.headwise_hadamard or args.headwise_mode != 'all' or not args.optimize:
            parser.error('QK joint A/B/C requires --headwise-hadamard --headwise-mode all --optimize')
        if args.load_calibrate_checkpoint or args.load_optimize_checkpoint:
            parser.error('QK joint A/B/C starts from a fresh floating-point model')
        if args.model not in ('vit_small', 'vit_base', 'deit_small', 'deit_base', 'deit_tiny', 'vit_tiny'):
            parser.error('QK joint A/B/C currently supports timm ViT/DeiT models')
        if min(args.qk_joint_steps, args.qk_joint_batch_size, args.qk_joint_holdout,
               args.qk_joint_eval_every) < 1 or args.qk_joint_lr <= 0:
            parser.error('QK joint sizes, steps, interval and learning rate must be positive')
    if args.attention_relation != 'none':
        expected_protocol = ('relation_v2_alignment' if args.attention_relation == 'aligned'
                             else 'relation_v1')
        if args.relation_protocol != expected_protocol:
            parser.error('Attention relation mode and --relation-protocol do not match')
        if args.qk_joint_variant != 'none':
            parser.error('Run attention relations separately from QK pre-calibration')
        if not args.optimize or not args.headwise_hadamard or args.headwise_mode != 'all':
            parser.error('Attention relations require --optimize --headwise-hadamard --headwise-mode all')
        if args.load_calibrate_checkpoint or args.load_optimize_checkpoint:
            parser.error('This attention-relation protocol starts from fresh FP calibration')
        if args.model not in ('vit_small', 'vit_base', 'deit_small', 'deit_base', 'deit_tiny', 'vit_tiny'):
            parser.error('Attention relations currently support timm ViT/DeiT models')
        if args.relation_queries < 1 or not math.isfinite(args.relation_weight) or args.relation_weight <= 0:
            parser.error('Relation query count and finite weight must be positive')
        if not 0 <= args.relation_start < args.relation_full <= 1:
            parser.error('Require 0 <= --relation-start < --relation-full <= 1')
    main(args)
