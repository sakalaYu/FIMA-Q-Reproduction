"""Verify no-rotation recipes and a fixed-sum staged depth baseline."""
import argparse
import ast
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import run_lsvit_mr as runner
from utils.lsvit_protocol import validate_lsvit_control
from utils import lsvit_mr as mr
import torch
from torch import nn


class AblationTests(unittest.TestCase):
    def parser(self):
        tree = ast.parse((ROOT / 'test_quant.py').read_text(encoding='utf-8'))
        fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'get_args_parser')
        scope = dict(argparse=argparse)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<parser>', 'exec'), scope)
        return scope['get_args_parser']()

    def test_stages_have_consistent_rotation(self):
        for rotation in ('none', 'fixed'):
            for variant in ('screen', 'relu'):
                a = runner.get_parser().parse_args(['--variant', variant, '--rotation', rotation])
                actual = self.parser().parse_args(runner.command(a, variant, Path('screen'))[3:])
                validate_lsvit_control(actual)
                self.assertEqual(actual.headwise_hadamard, rotation == 'fixed')
                if variant == 'relu':
                    self.assertEqual(actual.lsvit_control, 'plain' if rotation == 'none' else 'fixed')

    def test_identity_separates_rotation(self):
        a = runner.get_parser().parse_args(['--variant', 'relu'])
        b = runner.get_parser().parse_args(['--variant', 'relu', '--rotation', 'none'])
        self.assertNotEqual(runner.screen_directory(a, runner.controls.identity('fixed', a)),
                            runner.screen_directory(b, runner.controls.identity('plain', b)))

    def test_depth_counts_pilot_toward_total(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(2, 3)
                self.fc2 = nn.Linear(3, 2)
                self.act = nn.GELU()
        model = argparse.Namespace(blocks=[argparse.Namespace(mlp=MLP()) for _ in range(12)])
        steps = []
        x = torch.ones(4, 2)
        with patch.object(mr, 'teacher_features', return_value=(x, x)), \
             patch.object(mr, 'sample_activations', return_value=torch.ones(4)), \
             patch.object(mr, 'fit_a3_range', return_value=(1., 0.)), \
             patch.object(mr, 'score_mlp', return_value=(0.1, 0.2)), \
             patch.object(mr, 'train_fit', side_effect=lambda fit, x, y, device, n, clip: steps.append(n)):
            states, reports = mr.fit_with_residual_budget(model, None, 'cpu', 3407, 1, 'depth')
        expected = [2000]*4 + [3000]*4 + [4000]*4
        self.assertEqual([r['steps'] for r in reports], expected)
        self.assertEqual(steps[:12], [1000]*12)
        self.assertEqual(steps[12:], [n-1000 for n in expected])
        self.assertEqual(sum(steps), 36000)

    def test_wrong_rotation_checkpoint_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'mr_screen.json').write_text(json.dumps({'rotation': 'fixed'}))
            with self.assertRaisesRegex(RuntimeError, 'fingerprints differ'):
                mr.load_mlp_reconstruction(None, folder, 3407, 3000, 'sha', [], rotation='none')


if __name__ == '__main__':
    unittest.main()
