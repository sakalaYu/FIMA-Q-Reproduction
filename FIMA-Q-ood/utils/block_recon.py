import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
import timm
from timm.models.swin_transformer import window_partition, window_reverse
from utils.calibrator import QuantCalibrator
from quantizers.adaround import AdaRoundQuantizer
from quant_layers import *
from types import MethodType
import logging
import random
import copy
import time
import math
import json
from contextlib import nullcontext
from utils.forward_secant import forward_secant_normalizers, forward_secant_terms
from utils.robust_fisher import make_groups, balanced_indices, fisher_sample_terms, group_robust_loss


def patch_embed_forward(self, x):
    B, C, H, W = x.shape
    x = self.proj(x)
    if self.flatten:
        x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
    else:
        x = x.permute(0, 2, 3, 1)
    x = self.norm(x)
    if self.perturb:
        rand_perturb = torch.empty_like(x, dtype=torch.float).uniform_(1, 2) * self.r
        x = x + rand_perturb
    return x


def vit_block_forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
    x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
    if self.perturb:
        rand_perturb = torch.empty_like(x, dtype=torch.float).uniform_(1, 2) * self.r
        x = x + rand_perturb
        
    return x



def swin_block_forward(self, x):
    B, H, W, C = x.shape
    shortcut = x
    x = self.norm1(x)
    if self.shift_size > 0:
        shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
    else:
        shifted_x = x
    x_windows = window_partition(shifted_x, self.window_size)  # num_win*B, window_size, window_size, C
    x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # num_win*B, window_size*window_size, C
    attn_windows = self.attn(x_windows, mask=self.attn_mask)  # num_win*B, window_size*window_size, C
    attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
    shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C
    if self.shift_size > 0:
        x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
    else:
        x = shifted_x
    x = shortcut + self.drop_path(x)
    x = x.reshape(B, -1, C)
    x = x + self.drop_path(self.mlp(self.norm2(x)))
    x = x.reshape(B, H, W, C)
    if self.perturb:
        rand_perturb = torch.empty_like(x, dtype=torch.float).uniform_(1, 2) * self.r
        x = x + rand_perturb
    return x


def swin_patchmerging_forward(self, x):
    B, H, W, C = x.shape
    x = x.reshape(B, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 4, 2, 5).flatten(3)
    x = self.norm(x)
    x = self.reduction(x)
    if self.perturb:
        rand_perturb = torch.empty_like(x, dtype=torch.float).uniform_(1, 2) * self.r
        x = x + rand_perturb
    return x


class BlockReconstructor(QuantCalibrator):
    def __init__(self, model, optim_batch_size,calib_loader, metric="mse", temp=20, k=1,
                 dis_mode='q', p1=1., p2=1., iters=20000,
                 robust_beta=0.5, robust_temperature=0.5, qk_joint_options=None,
                 attention_relation_options=None, probe_kd_options=None, endpoint_options=None,
                 ls_mix_options=None, formal_budget=None,
                 token_weight_mode='none', token_weight_cls_scale=16.0):
        super().__init__(model, calib_loader)
        self.batch_size = optim_batch_size
        self.metric = metric
        self.k = k
        self.dis_mode = dis_mode
        self.p1 = p1
        self.p2 = p2
        self.iters = iters
        self.robust_beta = robust_beta
        self.robust_temperature = robust_temperature
        self.qk_joint_options = qk_joint_options
        self.qk_joint_results = []
        self.probe_kd_options = probe_kd_options
        self.probe_kd_results = []
        self.endpoint_options = endpoint_options
        self.endpoint_results = []
        self.ls_mix_options = ls_mix_options
        self.ls_mix_results = []
        self.formal_budget = formal_budget
        self.formal_budget_results = {}
        self.suffix_measurement = None
        self.token_weight_mode = token_weight_mode
        self.token_weight_cls_scale = token_weight_cls_scale
        self.token_weight_results = {}
        if qk_joint_options and attention_relation_options:
            raise ValueError('Run attention relations separately from QK pre-calibration')
        if attention_relation_options and metric != 'fisher_dplr':
            raise ValueError('Attention relations require fisher_dplr reconstruction')
        self.attention_relation_options = attention_relation_options
        self.attention_relation_results = []
        self.current_relation = None
        self.secant_update_count = 0
        self.secant_update_seconds = 0.
        self.secant_update_peak_bytes = 0
        self.blocks = {}
        self.quanted_blocks = []
        self.raw_pred_softmaxs = None
        self.temperature = temp
        types_of_block = [
            timm.layers.patch_embed.PatchEmbed,
            timm.models.vision_transformer.Block,
            timm.models.swin_transformer.SwinTransformerBlock,
            timm.models.swin_transformer.PatchMerging,
        ]
        for name, module in self.model.named_modules():
            if any(isinstance(module, t) for t in types_of_block) or name.split('.')[-1] == 'head':
                self.blocks[name] = module
                BlockReconstructor._prepare_module_data_init(module)
                
    @staticmethod
    def _prepare_module_data_init(module):
        module.raw_input = module.tmp_input = None
        module.raw_out = module.tmp_out = None
        module.raw_grad = module.tmp_grad = None
        module.quanted_input = module.quanted_out = None
        module.delta_out = module.inverse_B = None
        module.secant_direction = module.secant_kl = None
        module.robust_groups = None
        module.r=1e-6
        if isinstance(module, timm.layers.patch_embed.PatchEmbed):
            module.forward = MethodType(patch_embed_forward, module)
        elif isinstance(module, timm.models.vision_transformer.Block):
            module.forward = MethodType(vit_block_forward, module)
        elif isinstance(module, timm.models.swin_transformer.SwinTransformerBlock):
            module.forward = MethodType(swin_block_forward, module)
        elif isinstance(module, timm.models.swin_transformer.PatchMerging):
            module.forward = MethodType(swin_patchmerging_forward, module)
        module.perturb = False
                
    def set_block_mode(self, block, mode='raw'):
        for _, module in block.named_modules():
            if hasattr(module, 'mode'):
                module.mode = mode

    def replace_block(self, target_block, new_block):
        self._replace_block_recursive(self.model, target_block, new_block)

    def _replace_block_recursive(self, model, target_block, new_block):
        for name, child in model.named_children():
            if child is target_block:
                setattr(model, name, new_block)
            else:
                self._replace_block_recursive(child, target_block, new_block)
                
    def wrap_quantizers_in_net(self, block, name):
        print('wraping quantizers in {} ...'.format(name))
        for name, module in block.named_modules():
            if hasattr(module, 'w_quantizer'):
                if isinstance(module, MinMaxQuantLinear):
                    module.w_quantizer = AdaRoundQuantizer(uq = module.w_quantizer, 
                                                           weight_tensor = module.weight.view(module.n_V, module.crb_rows, module.in_features), 
                                                           round_mode='learned_hard_sigmoid')
                elif isinstance(module, MinMaxQuantConv2d):
                    module.w_quantizer = AdaRoundQuantizer(uq = module.w_quantizer, 
                                                           weight_tensor = module.weight.view(module.weight.shape[0], -1), 
                                                           round_mode='learned_hard_sigmoid')
                module.w_quantizer.soft_targets = True

    def set_qdrop(self, block, prob):
        for _, module in block.named_modules():
            if hasattr(module, 'mode'):
                if isinstance(module, MinMaxQuantLinear) or isinstance(module, MinMaxQuantConv2d):
                    if hasattr(module.a_quantizer, 'drop_prob'):
                        module.a_quantizer.drop_prob = prob
                elif isinstance(module, MinMaxQuantMatMul):
                    if hasattr(module.A_quantizer, 'drop_prob'):
                        module.A_quantizer.drop_prob = prob
                    if hasattr(module.B_quantizer, 'drop_prob'):
                        module.B_quantizer.drop_prob = prob

    def init_block_raw_data(self, block, name, device, qinp=False, keep_gpu=True):
        self.current_relation = None
        if self.attention_relation_options and name.startswith('blocks.') and hasattr(block, 'attn'):
            from utils.attention_relation import AttentionRelation
            self.current_relation = AttentionRelation(block, name, self.attention_relation_options)
        self.init_block_raw_inp_outp(block, device)
        if self.current_relation is not None:
            self.current_relation.finish_cache(len(block.raw_input), device, keep_gpu)
        if qinp and 'patch_embed' not in name:
            self.init_block_quanted_input(block, device)
        
        if self.metric == "fisher_brecq":
            self.init_block_brecq_hessian(block, device)

        if 'patch_embed' in name:
            block.quanted_input = block.raw_input

        if keep_gpu:
            block.raw_input, block.raw_out = block.raw_input.to(device), block.raw_out.to(device)
            if block.quanted_input is not None:
                block.quanted_input = block.quanted_input.to(device)
            if block.quanted_out is not None:
                block.quanted_out = block.quanted_out.to(device)
            if block.raw_grad is not None:
                block.raw_grad = block.raw_grad.to(device)

    def init_block_raw_inp_outp(self, block, device):
        logging.info('initializing raw input and raw output ...')
        for _name, _block in self.blocks.items():
            self.set_block_mode(_block, 'raw')
        hooks = []
        hooks.append(block.register_forward_hook(self.outp_forward_hook))
        hooks.append(block.register_forward_hook(self.single_input_forward_hook))
        if self.current_relation is not None:
            hooks.append(block.attn.matmul1.register_forward_hook(self.current_relation.cache_teacher))
        need_calculate_raw_softmax = False
        if self.raw_pred_softmaxs is None and self.metric in ["fisher_brecq", "fisher_lr", "fisher_diag",
                                                               "fisher_dplr", "forward_secant", "robust_fisher", "lsvit"]:
            need_calculate_raw_softmax = True
            self.raw_pred_softmaxs = []
        with torch.no_grad():
            for inp, target in self.calib_loader:
                inp = inp.to(device)
                pred = self.model(inp) / self.temperature
                if need_calculate_raw_softmax:
                    raw_pred_softmax = F.softmax(pred, dim=-1).detach()
                    self.raw_pred_softmaxs.append(raw_pred_softmax)
                torch.cuda.empty_cache()
        block.raw_out = torch.cat(block.tmp_out, dim=0)
        block.raw_input = torch.cat(block.tmp_input, dim=0)
        block.tmp_input, block.tmp_out = None, None
        for hook in hooks:
            hook.remove()
        torch.cuda.empty_cache()

    def init_block_quanted_input(self, block, device):
        logging.info('initializing quanted input ...')
        for _name, _block in self.blocks.items():
            self.set_block_mode(_block, 'quant_forward' if _name in self.quanted_blocks else 'raw')
        hook = block.register_forward_hook(self.single_input_forward_hook)
        with torch.no_grad():
            for i, (inp, target) in enumerate(self.calib_loader):
                inp = inp.to(device)
                pred = self.model(inp)
        torch.cuda.empty_cache()
        block.quanted_input = torch.cat(block.tmp_input, dim=0)
        block.tmp_input = None
        hook.remove()
        for _name, _block in self.blocks.items():
            self.set_block_mode(_block, 'raw')

    def init_block_brecq_hessian(self, block, device):
        logging.info('initializing brecq-fim ...')
        for _name, _block in self.blocks.items():
            self.set_block_mode(_block, 'quant_forward' if _name in self.quanted_blocks else 'raw')
        hook = block.register_full_backward_hook(self.grad_hook)
        for i, (inp, target) in enumerate(self.calib_loader):
            self.model.zero_grad()
            inp = inp.to(device)
            pred = self.model(inp) / self.temperature
            loss = F.kl_div(F.log_softmax(pred, dim=-1), self.raw_pred_softmaxs[i], reduction="batchmean")
            loss.backward()
            torch.cuda.empty_cache()
        raw_grads = torch.cat(block.tmp_grad, dim=0)
        block.raw_grad = raw_grads.abs().reshape(raw_grads.shape[0], -1)
        hook.remove()
        del raw_grads
        for _name, _block in self.blocks.items():
            self.set_block_mode(_block, 'raw')
        torch.cuda.empty_cache()

    def new_fisher_ro(self, block, device, token_scores=False):
        print('updating fisher information matrix ...')
        hooks = []
        hooks.append(block.register_forward_hook(self.outp_forward_hook))
        hooks.append(block.register_full_backward_hook(self.grad_hook))
        if self.current_relation is not None:
            self.current_relation.begin_refresh()
            if self.current_relation.options['mode'] == 'aligned':
                hooks.append(block.attn.matmul1.register_forward_hook(
                    self.current_relation.refresh_score_forward))
            if self.current_relation.options['mode'] in ('fisher', 'aligned'):
                hooks.append(block.attn.matmul1.register_full_backward_hook(self.current_relation.score_gradient))
        for i, (inp, target) in enumerate(self.calib_loader):
            self.model.zero_grad()
            inp = inp.to(device)
            pred = self.model(inp) / self.temperature
            loss = F.kl_div(F.log_softmax(pred, dim=-1), self.raw_pred_softmaxs[i], reduction="batchmean")
            loss.backward()
            torch.cuda.empty_cache()
        raw_grad = torch.cat(block.tmp_grad, dim=0)
        # The cached Fisher backward already has one gradient per image and token.
        patch_scores = (raw_grad[:, 1:].norm(dim=-1).mean(dim=0)
                        if token_scores else None)
        raw_grad = raw_grad.reshape(raw_grad.shape[0], -1).abs()
        raw_grad = raw_grad.mean(dim=0).unsqueeze(0) # (1, N)
        q_out = torch.cat(block.tmp_out, dim=0).to(block.raw_out.device)
        if self.metric == 'robust_fisher' and block.robust_groups is None:
            teacher_prob = torch.cat(self.raw_pred_softmaxs, dim=0)
            sample_error = (q_out - block.raw_out).square().flatten(1).mean(dim=1)
            block.robust_groups = make_groups(teacher_prob, sample_error)
            counts = torch.bincount(block.robust_groups, minlength=4).tolist()
            logging.info('robust Fisher groups (entropy x block error): %s', counts)
        delta_out = (q_out - block.raw_out).abs().mean(dim=0).reshape(1, -1) # (1, N)
        block.tmp_grad = block.tmp_out = None
        for hook in hooks:
            hook.remove()
        if self.current_relation is not None:
            self.current_relation.end_refresh()
        
        if block.raw_grad is None:
            block.raw_grad = raw_grad
            block.delta_out = delta_out
        else:
            block.raw_grad = torch.cat([block.raw_grad, raw_grad], dim=0) # (k, N)
            block.delta_out = torch.cat([block.delta_out, delta_out], dim=0) # (k, N)
        block.inverse_B = torch.linalg.inv(block.delta_out.to(device) @ block.delta_out.transpose(1, 0).to(device)) # (k, k)
        # block.inverse_B = torch.eye(block.raw_grad.shape[0]).to(device)
        del raw_grad, delta_out
        torch.cuda.empty_cache()
        return patch_scores

    def new_forward_secant(self, block, device, training_drop_prob):
        """Refresh signed directions and KL anchors without backward.

        The anchor forward uses the same QDrop distribution as local block
        reconstruction.  Otherwise the secant direction would describe fully
        quantized activations while the optimized error is sampled with QDrop.
        """
        print('updating forward secant directions (QDrop p={:.3g}) ...'.format(
            training_drop_prob))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            baseline_memory = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            baseline_memory = 0
        started = time.perf_counter()
        hook = block.register_forward_hook(self.outp_forward_hook)
        sample_kls = []
        self.set_qdrop(block, training_drop_prob)
        try:
            with torch.no_grad():
                for i, (inp, target) in enumerate(self.calib_loader):
                    inp = inp.to(device)
                    pred = self.model(inp) / self.temperature
                    per_sample_kl = F.kl_div(
                        F.log_softmax(pred, dim=-1),
                        self.raw_pred_softmaxs[i],
                        reduction='none',
                    ).sum(dim=-1).clamp_min(0)
                    sample_kls.append(per_sample_kl.detach().cpu())
        finally:
            hook.remove()
            # Keep the local reconstruction distribution unchanged after the
            # full-model anchor pass, including when that pass raises.
            self.set_qdrop(block, training_drop_prob)
        q_out = torch.cat(block.tmp_out, dim=0).to(block.raw_out.device)
        block.tmp_out = None
        block.secant_direction = (q_out - block.raw_out).detach()
        block.secant_kl = torch.cat(sample_kls, dim=0).to(block.raw_out.device)
        if len(block.secant_direction) != len(block.raw_out) or len(block.secant_kl) != len(block.raw_out):
            raise RuntimeError('Forward secant cache does not match the calibration sample count')
        if not torch.isfinite(block.secant_direction).all() or not torch.isfinite(block.secant_kl).all():
            raise RuntimeError('Forward secant cache contains non-finite values')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            incremental_peak = max(0, torch.cuda.max_memory_allocated(device) - baseline_memory)
        else:
            incremental_peak = 0
        elapsed = time.perf_counter() - started
        self.secant_update_count += 1
        self.secant_update_seconds += elapsed
        self.secant_update_peak_bytes = max(self.secant_update_peak_bytes, incremental_peak)
        print('forward secant update: {:.3f}s, mean KL: {:.6g}, incremental peak: {:.2f} MiB'.format(
            elapsed, float(block.secant_kl.mean()), incremental_peak / 2**20))
        del q_out, sample_kls
        torch.cuda.empty_cache()
            
    def reconstruct_single_block(self, name, block, device,
                                 batch_size: int = 32, iters: int = 20000, weight: float = 0.01,
                                 b_range: tuple = (20, 2), warmup: float = 0.2, lr: float = 4e-5, p: float = 2.0,
                                 quant_act = False, mode = 'qdrop', drop_prob: float = 1.0):
        probe = None
        if self.probe_kd_options and name.startswith('blocks.'):
            from utils.semantic_probe_kd import SemanticProbeKD
            if block.raw_out.ndim != 3:
                raise ValueError('Semantic probe KD requires ViT CLS-token outputs')
            probe = SemanticProbeKD(block.raw_out[:, 0], torch.cat(self.raw_pred_softmaxs),
                                    self.temperature, self.probe_kd_options, device)
            logging.info('Probe KD fitted: %s', json.dumps(dict(block=name, **probe.report()), sort_keys=True))
        self.wrap_quantizers_in_net(block, name)
        self.set_block_mode(block, 'quant_forward')
        for _name, module in block.named_modules():
            if hasattr(module, 'training_mode'):
                module.init_training()
        if mode == 'qdrop':
            self.set_qdrop(block, drop_prob)
        w_params, a_params = [], []
        for _name, module in block.named_modules():
            if hasattr(module, 'mode'):
                if isinstance(module, MinMaxQuantLinear) or isinstance(module, MinMaxQuantConv2d):
                    w_params += [module.w_quantizer.alpha]
                    if quant_act:
                        module.a_quantizer.scale.requires_grad = True
                        a_params += [module.a_quantizer.scale]
                    else:
                        module.mode = 'debug_only_quant_weight'
                elif isinstance(module, MinMaxQuantMatMul):
                    if quant_act:
                        module.A_quantizer.scale.requires_grad = True
                        module.B_quantizer.scale.requires_grad = True
                        a_params += [module.A_quantizer.scale, module.B_quantizer.scale]
                    else:
                        module.mode = 'raw'
        w_optimizer = torch.optim.Adam(w_params)
        a_optimizer = torch.optim.Adam(a_params, lr=lr) if len(a_params) != 0 else None
        a_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(a_optimizer, T_max=iters, eta_min=0.) if len(a_params) != 0 else None
        token_mode = self.token_weight_mode if name.startswith('blocks.') else 'none'
        loss_func = LossFunction(block, round_loss='relaxation', weight=weight, max_count=iters, 
                                 rec_loss=self.metric if 'head' not in name else 'kl_div',
                                 b_range=b_range, decay_start=0, warmup=warmup, p1=self.p1, p2=self.p2,
                                 robust_beta=self.robust_beta, robust_temperature=self.robust_temperature)
        i_change = max(1, math.floor(iters / self.k))
        if loss_func.rec_loss == 'robust_fisher':
            self.new_fisher_ro(block, device)
        endpoint = self.endpoint_options if name.startswith('blocks.') else None
        ls_mix = self.ls_mix_options if name.startswith('blocks.') and loss_func.rec_loss == 'lsvit' else None
        budget_probe = self.formal_budget and name in self.formal_budget['budgets']
        if budget_probe:
            from utils.formal_budget import PILOT_STEPS, hard_probe_nmse
        smoke = self.formal_budget and self.formal_budget.get('token_smoke_steps')
        suffix = self.formal_budget and self.formal_budget.get('suffix_probe')
        suffix_steps = suffix['steps'] if suffix else ()
        suffix_checks = self.suffix_measurement is not None and budget_probe
        suffix_select = suffix_checks and suffix['mode'] == 'select'
        endpoint_curve, endpoint_states = [], {}
        smoke_steps = suffix_steps[-1] if suffix and suffix['smoke'] else smoke
        for it in range(smoke_steps or iters):
            if budget_probe and it == PILOT_STEPS:
                started = time.perf_counter()
                score = hard_probe_nmse(self, block, self.formal_budget['probe_batches'], device)
                self.formal_budget_results[name] = dict(steps=iters, probe_step=it, hard_nmse=score,
                    probe_seconds=time.perf_counter() - started)
                logging.info('Formal budget probe %s: hard NMSE %.8g at step %d; block budget %d',
                             name, score, it, iters)
            if ls_mix and it == iters // 2:
                from utils.lsvit_adapter import probe_ls_mix
                pair_dir = ls_mix.get('pair_dir') if name == 'blocks.0' else None
                report = probe_ls_mix(self, block, device, loss_func, ls_mix['seed'],
                                      fingerprint_probe=bool(pair_dir))
                if pair_dir:
                    from utils.lsvit_pair import fingerprint, verify_first_branch
                    signature = dict(step=it, snapshot_sha256=ls_mix['snapshot_sha256'],
                        data_hashes=ls_mix['data_hashes'], model_sha256=fingerprint(self.model.state_dict()),
                        optimizer_sha256=fingerprint((w_optimizer.state_dict(), a_optimizer.state_dict(),
                                                      a_scheduler.state_dict())),
                        ls_sha256=fingerprint((block.ls_diagonal, block.ls_root,
                                               loss_func.init_loss_1, loss_func.init_loss_2)),
                        rng_sha256=fingerprint((torch.get_rng_state(), torch.cuda.get_rng_state(device))),
                        probe_sha256=report['probe_sha256'])
                    verify_first_branch(pair_dir, ls_mix['mode'], signature)
                    report['pair_start'] = signature
                if ls_mix['mode'] == 'mix-adaptive':
                    loss_func.ls_mix_weight = report['suggested_weight']
                report.update(block=name, step=it, applied_weight=loss_func.ls_mix_weight)
                self.ls_mix_results.append(report)
                logging.info('LS mixture probe: %s', json.dumps(report, sort_keys=True))
            idx = (balanced_indices(block.robust_groups, batch_size)
                   if loss_func.rec_loss == 'robust_fisher'
                   else torch.randperm(block.raw_input.size(0))[:batch_size])
            if mode == 'qdrop':
                cur_quant_inp = block.quanted_input[idx].to(device) if block.quanted_input is not None else block.raw_input[idx].to(device)
                cur_fp_inp = block.raw_input[idx].to(device)
                cur_inp = torch.where(torch.rand_like(cur_quant_inp) < drop_prob, cur_quant_inp, cur_fp_inp)
            elif mode == 'rinp':
                cur_inp = block.raw_input[idx].to(device)
            elif mode == 'qinp':
                cur_inp = block.quanted_input[idx].to(device)
            cur_out = block.raw_out[idx].to(device)
            
            loss_func.update_fisher = False
            if loss_func.rec_loss == 'lsvit':
                if it == 0:
                    from utils.lsvit_adapter import estimate_lsvit
                    estimate_lsvit(self, block, device)
                    logging.info('LS-ViT curvature initialized for %s', name)
                cur_grad = None
            elif loss_func.rec_loss in ["fisher_lr", "fisher_diag", "fisher_dplr", "robust_fisher"] :
                if self.dis_mode in ['q']:
                    if it % i_change == 0 and (it > 0 or self.metric != 'robust_fisher'):
                        patch_scores = self.new_fisher_ro(
                            block, device, token_scores=(it == 0 and token_mode == 'gradient'))
                        if it == 0 and token_mode != 'none':
                            from utils.token_weight import matched_token_weights
                            if cur_out.ndim != 3 or cur_out.size(1) < 2:
                                raise ValueError('Token weighting requires CLS and patch token outputs')
                            weights, source = matched_token_weights(
                                cur_out.size(1), self.token_weight_cls_scale, device, patch_scores)
                            loss_func.token_scale = weights.sqrt().view(1, -1, 1)
                            self.token_weight_results[name] = dict(
                                source=source, tokens=weights.numel(), cls=float(weights[0]),
                                patch_sum=float(weights[1:].sum()), patch_min=float(weights[1:].min()),
                                patch_max=float(weights[1:].max()), patch_std=float(weights[1:].std(unbiased=False)))
                            logging.info('Token weighting %s: %s',
                                         name, self.token_weight_results[name])
                        loss_func.update_fisher = True
                elif self.dis_mode in ['qf']:
                    if it in range(self.k) and (it > 0 or self.metric != 'robust_fisher'):
                        self.new_fisher_ro(block, device)
                        loss_func.update_fisher = True
                cur_grad = block.raw_grad.to(device)
            elif loss_func.rec_loss == "forward_secant":
                if self.dis_mode == 'q':
                    if it % i_change == 0:
                        self.new_forward_secant(block, device, drop_prob)
                        loss_func.update_fisher = True
                elif self.dis_mode == 'qf':
                    if it in range(self.k):
                        self.new_forward_secant(block, device, drop_prob)
                        loss_func.update_fisher = True
                else:
                    raise ValueError('Unsupported forward secant refresh mode')
                cur_grad = (block.secant_direction[idx].to(device), block.secant_kl[idx].to(device))
            elif self.metric == "fisher_brecq" :
                cur_grad = block.raw_grad[idx].to(device)
            else:
                cur_grad = None
            w_optimizer.zero_grad()
            if quant_act:
                a_optimizer.zero_grad()
            relation = self.current_relation
            coefficient = relation.coefficient(it + 1, iters) if relation is not None else 0.0
            capture = relation.capture_student(coefficient > 0) if relation is not None else nullcontext()
            with capture:
                out_quant = block(cur_inp)
                if 'head' not in name:
                    err = loss_func(out_quant, cur_out, cur_grad,
                                    groups=block.robust_groups[idx].to(device)
                                    if loss_func.rec_loss == 'robust_fisher' else None)
                else:
                    err = loss_func(out_quant, cur_out)
                if coefficient > 0:
                    err = err + relation.loss(idx, loss_func.last_rec_loss, coefficient, it + 1)
                if probe is not None:
                    err = err + probe.loss(out_quant[:, 0], idx, it + 1, iters)
                if smoke_steps and not bool(torch.isfinite(err)):
                    raise RuntimeError(f'Non-finite reconstruction loss in smoke test: {name}, step {it + 1}')
                err.backward()
            w_optimizer.step()
            if quant_act:
                a_optimizer.step()
                a_scheduler.step()
            if suffix_checks and it + 1 in suffix_steps:
                scores = self.suffix_measurement.score(block)
                endpoint_curve.append(dict(step=it + 1, **scores))
                logging.info('CLS suffix probe %s step %d: %s', name, it + 1, scores)
                if suffix_select and it + 1 != suffix_steps[-1]:
                    endpoint_states[it + 1] = [
                        p.detach().to(device='cpu', copy=True) for p in w_params + a_params]
        if suffix_checks:
            from utils.suffix_probe import choose_endpoint
            selected = choose_endpoint(endpoint_curve) if suffix_select else endpoint_curve[-1]['step']
            if selected in endpoint_states:
                with torch.no_grad():
                    for param, value in zip(w_params + a_params, endpoint_states[selected]):
                        param.copy_(value)
            self.suffix_results[name] = dict(selected_step=selected, trajectory=endpoint_curve)
            logging.info('CLS suffix endpoint %s: selected step %d', name, selected)
        if probe is not None:
            report = dict(block=name, **probe.report())
            self.probe_kd_results.append(report)
            logging.info('Probe KD result: %s', json.dumps(report, sort_keys=True))
            del probe
        if endpoint:
            if endpoint['mode'] == 'hard_scale':
                from utils.hard_scale_repair import repair_block_scales
                report = repair_block_scales(block, name, device, endpoint, drop_prob)
            elif endpoint['mode'] == 'soft_extra':
                from utils.hard_scale_repair import continue_soft_block
                report = continue_soft_block(block, name, device, endpoint, loss_func,
                    w_optimizer, a_optimizer, lr, drop_prob, b_range[-1])
            else:
                from utils.hard_scale_repair import path_diagnostics
                after = path_diagnostics(block,
                    list(range(len(block.raw_input) - endpoint['holdout'], len(block.raw_input))),
                    device, endpoint['batch_size'], endpoint['seed'] + 17001 + int(name.split('.')[-1]), drop_prob)
                report = dict(block=name, mode=endpoint['mode'], diagnostics_after=after)
            self.endpoint_results.append(report)
            logging.info('Endpoint block result: %s', json.dumps(report, sort_keys=True))
        torch.cuda.empty_cache()
        # Finish optimization, use hard rounding.
        for name, module in block.named_modules():
            if hasattr(module, 'w_quantizer'):
                module.w_quantizer.soft_targets = False
            if hasattr(module, 'mode'):
                module.mode = 'raw'
            if hasattr(module, 'training_mode'):
                module.end_training()
        self.set_qdrop(block, 1.0)
        if self.current_relation is not None:
            report = self.current_relation.report()
            self.attention_relation_results.append(report)
            logging.info('Attention relation result: %s', json.dumps(report, sort_keys=True))
            self.current_relation.close()
            self.current_relation = None
        del block.raw_input, block.raw_out, block.raw_grad, block.quanted_input
        block.secant_direction = block.secant_kl = None
        block.robust_groups = None
        if self.metric == 'lsvit':
            block.ls_diagonal = block.ls_root = None
        torch.cuda.empty_cache()
    

    def reconstruct_model(self, quant_act: bool = False, mode: str = 'qdrop', drop_prob: float = 1.0, keep_gpu: bool = True):
        device = next(self.model.parameters()).device
        for name, module in self.model.named_modules():
            if hasattr(module, 'mode'):
                module.mode = 'raw'
        suffix = self.formal_budget and self.formal_budget.get('suffix_probe')
        if suffix:
            from utils.suffix_probe import SuffixProbe
            self.suffix_results = {}
            self.suffix_measurement = SuffixProbe(self, device, suffix['splits'])
        for idx, name in enumerate(self.blocks.keys()):
            block = self.blocks[name]
            logging.info('reconstructing {} ...'.format(name))
            self.init_block_raw_data(block, name, device, qinp=(mode != 'rinp'), keep_gpu=keep_gpu)
            if self.qk_joint_options and name.startswith('blocks.') and hasattr(block, 'attn'):
                from utils.qk_joint import calibrate_qk_block
                self.qk_joint_results.append(calibrate_qk_block(
                    self, name, block, device, self.qk_joint_options))
            logging.info('adaround training for {} ...'.format(name))
            if self.formal_budget:
                from utils.hard_scale_repair import isolated_rng
                steps = self.formal_budget['budgets'].get(name, self.iters)
                with isolated_rng(device, self.formal_budget['seed'] + 31000 + idx):
                    self.reconstruct_single_block(name, block, device, iters=steps,
                                                  quant_act=quant_act, mode=mode, drop_prob=drop_prob)
            else:
                self.reconstruct_single_block(name, block, device, iters=self.iters,
                                              quant_act=quant_act, mode=mode, drop_prob=drop_prob)
            if self.qk_joint_options and name.startswith('blocks.') and hasattr(block, 'attn'):
                from utils.qk_joint import post_round_teacher_kl
                result = self.qk_joint_results[-1]
                result['teacher_kl_post_round'] = post_round_teacher_kl(
                    self, block, result['holdout_samples'],
                    self.qk_joint_options['batch_size'], device)
                logging.info('QK post-round result: %s', json.dumps(result, sort_keys=True))
            self.quanted_blocks.append(name)
            logging.info('finished reconstructing {}.'.format(name))
            if self.formal_budget and self.formal_budget.get('token_smoke_steps') and name == 'blocks.0':
                return
            if suffix and suffix['smoke'] and name == 'blocks.0':
                self.suffix_measurement = None
                return
        self.suffix_measurement = None
        for name, module in self.model.named_modules():
            if hasattr(module, 'mode'):
                module.mode = 'quant_forward'
            if hasattr(module, 'w_quantizer'):
                module.weight.data.copy_(module.w_quantizer.get_hard_value(module.weight.data))
                del module.w_quantizer.alpha
                module.w_quantizer.round_mode = "nearest"
        if self.metric == 'forward_secant':
            print('forward secant refresh summary: count={}, total={:.3f}s, max incremental peak={:.2f} MiB'.format(
                self.secant_update_count, self.secant_update_seconds,
                self.secant_update_peak_bytes / 2**20))

        
class LossFunction:
    def __init__(self,
                 block,
                 round_loss: str = 'relaxation',
                 weight: float = 1.,
                 rec_loss: str = 'mse',
                 max_count: int = 2000,
                 b_range: tuple = (10, 2),
                 decay_start: float = 0.0,
                 warmup: float = 0.0,
                 p1: float = 2.,
                 p2: float = 2.,
                 robust_beta: float = 0.5,
                 robust_temperature: float = 0.5):

        self.block = block
        self.round_loss = round_loss
        self.weight = weight
        self.rec_loss = rec_loss
        self.token_scale = None
        self.loss_start = max_count * warmup
        self.p1 = p1
        self.p2 = p2
        self.robust_beta = robust_beta
        self.robust_temperature = robust_temperature
        self.temp_decay = LinearTempDecay(max_count, rel_start_decay=warmup + (1 - warmup) * decay_start,
                                          start_b=b_range[0], end_b=b_range[1])
        self.count = 0
        self.update_fisher = False
        self.ls_mix_weight = 0.5
    
    @staticmethod
    def lp_loss(pred, tgt, p=2.0, reduction='none'):
        """
        loss function measured in L_p Norm
        """
        if reduction == 'none':
            return (pred-tgt).abs().pow(p).sum(1).mean()
        else:
            return (pred-tgt).abs().pow(p).mean()

    def __call__(self, pred, tgt, grad=None, groups=None):
        """
        Compute the total loss for adaptive rounding:
        rec_loss is the quadratic output reconstruction loss, round_loss is
        a regularization term to optimize the rounding policy

        :param pred: output from quantized model
        :param tgt: output from FP model
        :param grad: gradients to compute fisher information
        :return: total loss function
        """
        self.count += 1
        if self.rec_loss == 'mse':
            rec_loss = self.lp_loss(pred, tgt, p=2.0)
            if self.count == 1:
                self.init_loss_1 = rec_loss.detach()
            rec_loss = rec_loss / self.init_loss_1
        elif self.rec_loss == 'mae':
            rec_loss = self.lp_loss(pred, tgt, p=1.0)
            if self.count == 1:
                self.init_loss_1 = rec_loss.detach()
            rec_loss = rec_loss / self.init_loss_1
        elif self.rec_loss == 'fisher_lr':
            cha = (pred - tgt).abs().reshape(pred.shape[0], -1)
            loss_1 = (cha * grad.abs()).mean(dim=-1).pow(2).mean()
            if self.count == 1 or self.update_fisher:
                self.init_loss_1 = loss_1.detach()
            rec_loss = 2 * loss_1 / self.init_loss_1
        elif self.rec_loss == 'fisher_diag':
            cha = (pred - tgt).abs().reshape(pred.shape[0], -1)
            loss_2 = (cha.pow(2) * grad.abs().mean(dim=0)).mean()
            if self.count == 1 or self.update_fisher:
                self.init_loss_2 = loss_2.detach()
            rec_loss = 2 * loss_2 / self.init_loss_2
        elif self.rec_loss == 'lsvit':
            from utils.lsvit_adapter import ls_terms
            loss_1, loss_2 = ls_terms(pred, tgt, self.block.ls_diagonal, self.block.ls_root)
            if self.count == 1:
                self.init_loss_1 = loss_1.detach().clamp_min(1e-30)
                self.init_loss_2 = loss_2.detach().clamp_min(1e-30)
            diagonal, rank_one = loss_1 / self.init_loss_1, loss_2 / self.init_loss_2
            if self.ls_mix_weight == 0.5:
                rec_loss = diagonal + rank_one
            else:
                rec_loss = 2 * ((1 - self.ls_mix_weight) * diagonal + self.ls_mix_weight * rank_one)
        elif self.rec_loss == 'fisher_dplr':
            error = (pred - tgt).abs()
            if self.token_scale is not None:
                error = error * self.token_scale
            cha = error.reshape(pred.shape[0], -1)
            A = cha.unsqueeze(1) @ grad.abs().transpose(0, 1)
            loss_1 = (A @ self.block.inverse_B @ A.transpose(1, 2)).mean()
            loss_2 = (cha.pow(2) * grad.abs().mean(dim=0)).mean()
            if self.count == 1 or self.update_fisher:
                self.init_loss_1 = loss_1.detach()
                self.init_loss_2 = loss_2.detach()
            rec_loss = self.p1 * loss_1 / self.init_loss_1 + self.p2 * loss_2 / self.init_loss_2
        elif self.rec_loss == 'robust_fisher':
            if groups is None:
                raise ValueError('robust_fisher requires sample group IDs')
            low_rank, diagonal = fisher_sample_terms(pred, tgt, grad, self.block.inverse_B)
            if self.count == 1 or self.update_fisher:
                self.init_loss_1 = low_rank.detach().mean().clamp_min(1e-12)
                self.init_loss_2 = diagonal.detach().mean().clamp_min(1e-12)
            sample_loss = self.p1 * low_rank / self.init_loss_1 + self.p2 * diagonal / self.init_loss_2
            rec_loss = group_robust_loss(sample_loss, groups,
                                         self.robust_beta, self.robust_temperature)
            if self.count == 1 or self.count % 500 == 0:
                group_values = {
                    int(group): round(float(sample_loss[groups == group].detach().mean()), 4)
                    for group in torch.unique(groups, sorted=True)
                }
                logging.info('robust Fisher group losses: %s', group_values)
        elif self.rec_loss == 'forward_secant':
            direction, anchor_kl = grad
            loss_1, loss_2 = forward_secant_terms(pred, tgt, direction, anchor_kl)
            if self.count == 1 or self.update_fisher:
                self.init_loss_1, self.init_loss_2 = forward_secant_normalizers(direction, anchor_kl)
            rec_loss = self.p1 * loss_1 / self.init_loss_1 + self.p2 * loss_2 / self.init_loss_2
        elif self.rec_loss == 'fisher_brecq':
            cha = (pred - tgt).abs().reshape(pred.shape[0], -1)
            loss_1 = (cha.pow(2) * grad.pow(2)).mean()
            if self.count == 1:
                self.init_loss_1 = loss_1.detach()
            rec_loss = loss_1 / self.init_loss_1
        elif self.rec_loss == 'kl_div':
            rec_loss = F.kl_div(F.log_softmax(pred, dim=-1), F.softmax(tgt, dim=-1).detach(), reduction="batchmean")
        else:
            raise ValueError('Not supported reconstruction loss function: {}'.format(self.rec_loss))

        b = self.temp_decay(self.count)
        if self.count < self.loss_start or self.round_loss == 'none':
            b = round_loss = round_loss_pow2 = 0
        elif self.round_loss == 'relaxation':
            round_loss = 0
            for name, module in self.block.named_modules():
                if hasattr(module, 'w_quantizer'):
                    round_vals = module.w_quantizer.get_soft_targets()
                    round_loss += self.weight * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()
        else:
            raise NotImplementedError

        self.last_rec_loss = rec_loss.detach()
        total_loss = rec_loss + round_loss
        if self.count == 1 or self.count % 500 == 0:
            print('Total loss:\t{:.3f} (rec:{:.3f}, round:{:.3f})\tb={:.2f}\tcount={}'.format(
                  float(total_loss), float(rec_loss), float(round_loss), b, self.count))
        return total_loss


class LinearTempDecay:
    def __init__(self, t_max: int, rel_start_decay: float = 0.2, start_b: int = 10, end_b: int = 2):
        self.t_max = t_max
        self.start_decay = rel_start_decay * t_max
        self.start_b = start_b
        self.end_b = end_b

    def __call__(self, t):
        """
        Cosine annealing scheduler for temperature b.
        :param t: the current time step
        :return: scheduled temperature
        """
        if t < self.start_decay:
            return self.start_b
        else:
            rel_t = (t - self.start_decay) / (self.t_max - self.start_decay)
            return self.end_b + (self.start_b - self.end_b) * max(0.0, (1 - rel_t))
