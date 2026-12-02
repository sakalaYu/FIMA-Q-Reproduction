"""Hard-quantized reconstruction endpoint diagnostics for CLS-pooled ViT-S."""

from contextlib import contextmanager
import math


PROTOCOL = 'sun397_cls_suffix_selection_v1'
STEPS = (4000, 7000, 10000)
SMOKE_STEPS = (1, 2)
HOLDOUT = ('sun_holdout_a', 'sun_holdout_b')
MIN_GAIN = 0.01
MODES = ('audit', 'select')


def choose_endpoint(curve):
    """Keep the final state unless an earlier state wins on both SUN397 halves."""
    final = curve[-1]
    candidates = []
    for row in curve[:-1]:
        ratios = [row[name] / max(final[name], 1e-12) for name in HOLDOUT]
        if all(final[name] > 0 for name in HOLDOUT) and max(ratios) <= 1.0 - MIN_GAIN:
            candidates.append((sum(ratios), row['step']))
    return min(candidates)[1] if candidates else final['step']


@contextmanager
def raw_modes(model):
    saved = [(module, module.mode) for module in model.modules() if hasattr(module, 'mode')]
    try:
        for module, _ in saved:
            module.mode = 'raw'
        yield
    finally:
        for module, mode in saved:
            module.mode = mode


class SuffixProbe:
    def __init__(self, reconstructor, device, splits):
        import torch
        from utils.hard_scale_repair import isolated_rng

        self.reconstructor = reconstructor
        self.device = device
        self.splits = splits
        with torch.no_grad(), isolated_rng(device, 340800), raw_modes(reconstructor.model):
            self.references = {name: [self.features(x).cpu() for x in batches]
                               for name, batches in splits.items()}

    def features(self, batch):
        z = self.reconstructor.model.forward_features(batch.to(self.device))
        return z[:, 0].float()

    def score(self, block):
        import torch
        from utils.hard_scale_repair import isolated_rng, quantization_path

        reconstructor = self.reconstructor
        scores = {}
        with torch.no_grad(), isolated_rng(self.device, 340800), raw_modes(reconstructor.model):
            for name in reconstructor.quanted_blocks:
                reconstructor.set_block_mode(reconstructor.blocks[name], 'quant_forward')
            with quantization_path(block, soft=False, probability=1., training=False):
                for name, batches in self.splits.items():
                    error, energy = 0., 0.
                    for batch, reference in zip(batches, self.references[name]):
                        reference = reference.to(self.device)
                        error += float((self.features(batch) - reference).square().sum())
                        energy += float(reference.square().sum())
                    score = error / max(energy, 1e-12)
                    if not math.isfinite(score):
                        raise RuntimeError(f'Non-finite CLS feature NMSE for {name}')
                    scores[name] = score
        return scores
