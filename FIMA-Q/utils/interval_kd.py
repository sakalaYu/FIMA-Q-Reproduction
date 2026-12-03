"""Distill a ViT block through its frozen floating-point suffix."""

import logging
from contextlib import contextmanager
from itertools import chain

import torch


PROTOCOL = 'prefix_interval_v1'
MODES = ('point', 'interval')
SAMPLES = 128
BATCH_SIZE = 4
EVERY = 32
WEIGHT = 1.0
SMOKE_STEPS = 2
EPS = 1e-12


def project(current, upstream):
    """Project the student feature onto the clean-to-prefix teacher segment."""
    squared = upstream.square().sum(dim=-1, keepdim=True)
    beta = -(current * upstream).sum(dim=-1, keepdim=True) / squared.clamp_min(EPS)
    return torch.where(squared > EPS, beta.clamp(0, 1), 0)


def cls_suffix(model, index, tokens):
    for i in range(index + 1, len(model.blocks)):
        tokens = model.blocks[i](tokens)
    return model.norm(tokens)[:, 0].float()


@contextmanager
def frozen(parameters):
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    for parameter in trainable:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)


class IntervalKD:
    def __init__(self, model, block, name, device, spec, seed):
        self.model, self.block, self.device = model, block, device
        self.index = int(name.rsplit('.', 1)[1])
        self.mode, self.smoke = spec['mode'], spec['smoke']
        self.inputs = block.quanted_input
        self.calls = 0
        self.total = torch.zeros((), device=device)
        self.beta_total = torch.zeros(3, device=device)
        generator = torch.Generator().manual_seed(seed)
        sample_count = BATCH_SIZE if self.smoke else SAMPLES
        if self.inputs is None or block.raw_out.ndim != 3 or len(self.inputs) < sample_count:
            raise ValueError('Interval KD requires cached ViT token outputs and a hard quantized prefix')
        for module in model.modules():
            if hasattr(module, 'mode') and module.mode != 'raw':
                raise RuntimeError('Interval KD teacher must use the raw path when caching targets')
        self.indices = torch.randperm(len(self.inputs), generator=generator)[:sample_count].split(BATCH_SIZE)
        self.targets = []
        with torch.no_grad():
            for indices in self.indices:
                x = self.inputs[indices].to(device)
                clean = cls_suffix(model, self.index, block.raw_out[indices].to(device))
                prefix = cls_suffix(model, self.index, block(x))
                self.targets.append((clean, prefix))
        logging.info('KD %s %s: cached %d SUN397 fit examples', self.mode, name, sample_count)

    def loss(self, step):
        if step % EVERY != 0 and not (self.smoke and step == 1):
            return None
        from utils.hard_scale_repair import quantization_path

        batch = self.calls % len(self.indices)
        x = self.inputs[self.indices[batch]].to(self.device)
        clean, prefix = self.targets[batch]
        with quantization_path(self.block, soft=True, probability=1.0):
            tokens = self.block(x)
        suffix_params = chain(self.model.norm.parameters(),
                              *(self.model.blocks[i].parameters()
                                for i in range(self.index + 1, len(self.model.blocks))))
        with frozen(suffix_params):
            student = cls_suffix(self.model, self.index, tokens)
        upstream = prefix - clean
        current = student - prefix
        if self.mode == 'interval':
            beta = project(current.detach(), upstream)
            error = current + beta * upstream
            self.beta_total += torch.stack((beta.mean(), (beta == 0).float().mean(),
                                           (beta == 1).float().mean()))
        else:
            error = student - clean
        loss = (error.square().mean(dim=-1) / clean.square().mean(dim=-1).clamp_min(EPS)).mean()
        self.total += loss.detach()
        self.calls += 1
        return WEIGHT * loss

    def report(self):
        report = dict(calls=self.calls, mean_loss=float(self.total) / self.calls)
        if self.mode == 'interval':
            mean, zero, one = (self.beta_total / self.calls).tolist()
            report.update(beta_mean=mean, beta_zero=zero, beta_one=one,
                          beta_interior=max(0.0, 1.0 - zero - one))
        return report


def check_gradients(loss, groups):
    params = [parameter for group in groups for parameter in group]
    gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    offset = 0
    for group in groups:
        present = [grad for grad in gradients[offset:offset + len(group)] if grad is not None]
        if (not present or any(not torch.isfinite(grad).all() for grad in present)
                or not any(torch.count_nonzero(grad) for grad in present)):
            raise RuntimeError('KD smoke requires finite nonzero gradients for rounding and scales')
        offset += len(group)


@torch.no_grad()
def diagnose(teacher, student, batches, device):
    selected = (0, 6, len(teacher.blocks) - 1)
    captured = {}

    def capture(index):
        def hook(_, args, out):
            captured[index] = (args[0], out)
        return hook

    hooks = [student.blocks[i].register_forward_hook(capture(i)) for i in selected]
    rows = {i: [] for i in selected}
    try:
        for batch in batches:
            x = batch.to(device)
            clean = teacher.forward_features(x)[:, 0].float()
            captured.clear()
            student.forward_features(x)
            for i in selected:
                quant_input, quant_out = captured[i]
                prefix = cls_suffix(teacher, i, teacher.blocks[i](quant_input))
                output = cls_suffix(teacher, i, quant_out)
                upstream, current = prefix - clean, output - prefix
                beta = project(current, upstream).squeeze(-1)
                clean_error = (output - clean).square().mean(dim=-1)
                interval_error = (current + beta[:, None] * upstream).square().mean(dim=-1)
                energy = clean.square().mean(dim=-1).clamp_min(EPS)
                rows[i].append(torch.stack((beta, upstream.norm(dim=-1), current.norm(dim=-1),
                                            clean_error / energy, interval_error / energy), dim=1).cpu())
    finally:
        for hook in hooks:
            hook.remove()

    result = {}
    for i, values in rows.items():
        stats = []
        values = torch.cat(values)
        if not torch.isfinite(values).all():
            raise RuntimeError(f'Non-finite CLS diagnostic for blocks.{i}')
        for split in values.chunk(2):
            beta, upstream, current, point, interval = split.T
            stats.append(dict(images=len(split), beta_zero=float((beta == 0).float().mean()),
                              beta_one=float((beta == 1).float().mean()),
                              beta_interior=float(((beta > 0) & (beta < 1)).float().mean()),
                              upstream_rms_norm=float(upstream.square().mean().sqrt()),
                              current_rms_norm=float(current.square().mean().sqrt()),
                              point_nmse=float(point.mean()), interval_nmse=float(interval.mean())))
        result[f'blocks.{i}'] = stats
    return result
