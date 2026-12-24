"""Regression tests for f9 paired latent conditioning and training."""

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from VAE.flow.data import LatentStats
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow, sample_cfg, sample_memory
from VAE.flow.train_e2e import (
    TrainE2EConfig, FastEMA, f9_batch, f9_count, f9_indices, init_f9, make_optimizer, save, parse_args,
)


class F9Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        cfg = E2EDiTConfig(depth=9, d_model=32, heads=4, ffn=64, time_dim=32, ref_hidden=32, ref_blocks=1)
        self.base = E2EDiTFlow(cfg)
        for p in self.base.parameters():
            if p.detach().abs().max() == 0:
                torch.nn.init.normal_(p, std=.05)
        self.net = E2EDiTFlow(replace(cfg, paired_local=True))
        init_f9(self.net, dict(ema=self.base.state_dict(), flow_config=asdict(cfg)))
        self.hw, self.std = torch.randn(2, 2, 8, 4, 8, 8)
        self.target, self.x = torch.randn(2, 2, 4, 8, 8)
        self.t = torch.rand(2)
        self.cfg = TrainE2EConfig(f9_init="base", lr=3e-4, writers_per_batch=1, chars_per_writer=32)

    def activate(self):
        for layer in (*self.net.paired.content_out, *self.net.paired.local_out):
            torch.nn.init.normal_(layer.weight, std=.025)

    def solve(self, model, hw, std, **kwargs):
        return sample_cfg(model, hw, std, self.target, steps=3, initial_noise=self.x, **kwargs)

    def test_scratch_configuration(self):
        def config(args):
            return TrainE2EConfig(**{k: getattr(args, k) for k in TrainE2EConfig.__dataclass_fields__})
        normal = config(parse_args(False, []))
        self.assertFalse(normal.is_f9)
        warm = config(parse_args(True, []))
        self.assertTrue(warm.is_f9 and warm.f9_init and not warm.f9_scratch)
        self.assertEqual(warm.backbone_scale, .1)
        args = parse_args(True, ["--from-scratch"])
        cfg = config(args)
        self.assertTrue(cfg.is_f9 and cfg.f9_scratch)
        self.assertFalse(cfg.f9_init)
        self.assertEqual(args.output, "runs/flow/f9/large")
        self.assertEqual(parse_args(True, []).output, "runs/flow/f9/warm/train")
        self.assertEqual(warm.f9_init, "runs/flow/f8/last.pt")
        self.assertEqual((cfg.writers_per_batch, cfg.chars_per_writer, cfg.steps), (24, 32, 1_000_000))
        net = E2EDiTFlow(self.net.config)
        opt = make_optimizer(net, cfg, torch.device("cpu"))
        self.assertEqual([p["lr"] for p in opt.param_groups], [3e-4, 3e-4])
        self.assertEqual(parse_args(True, ["--resume", args.output+"/last.pt"]).output.replace(chr(92), "/"),
                         args.output)

    def test_zero_init_and_mass(self):
        expected = self.solve(self.base, self.hw, self.std)
        for n in (1, 2, 4):
            torch.testing.assert_close(self.solve(self.net, self.hw.repeat(1,n,1,1,1),
                                                  self.std.repeat(1,n,1,1,1)), expected,
                                       rtol=1e-5, atol=3e-6)

    def test_active_permutation_padding_and_replication(self):
        self.activate()
        expected = self.solve(self.net, self.hw, self.std)
        perm = torch.randperm(8)
        torch.testing.assert_close(self.solve(self.net, self.hw[:, perm], self.std[:, perm]), expected)
        hw, std = self.hw.repeat(1,4,1,1,1), self.std.repeat(1,4,1,1,1)
        torch.testing.assert_close(self.solve(self.net, hw, std), expected)
        mask = torch.ones(2, 32, dtype=torch.bool)
        mask[0, 8:] = False
        hw[~mask] = -50
        std[~mask] = 50
        torch.testing.assert_close(self.solve(self.net, hw, std, ref_mask=mask), expected)

    def test_cfg_and_cached_solver(self):
        self.activate()
        args = (self.target, self.x, self.t)
        drop = torch.ones(2, dtype=torch.bool)
        u = self.net(self.hw, self.std, *args, drop_mask=drop)
        torch.testing.assert_close(u, self.net(-self.hw, -self.std, *args, drop_mask=drop))
        self.assertFalse(torch.allclose(u, self.net(self.hw, self.std, -self.target, self.x, self.t, drop_mask=drop)))
        memory = self.net.encode_memory(self.hw, self.std)
        x = self.x
        for i in range(3):
            args = (self.target, x, torch.full((2,), i/3))
            u = self.net(self.hw, self.std, *args, drop_mask=drop)
            c = self.net(self.hw, self.std, *args)
            x = x + (2*c-u)/3
        got = sample_memory(self.net, memory, self.target, self.x, steps=3)
        torch.testing.assert_close(x, got)
        for mode in ("off", "shuffle"):
            self.assertFalse(torch.allclose(got, self.solve(self.net, self.hw, self.std, local_mode=mode)))

    def test_sampling_schedule_and_exclusion(self):
        for start in (0, 1230, 999990):
            self.assertEqual(sorted(f9_count(i, 17) for i in range(start, start+10)), [8]*6+[16]*3+[32])
        for n in (8,16,32):
            rows, idx = f9_indices(3, 32, n, "cpu")
            self.assertEqual(idx.shape, (3,32,n))
            self.assertFalse((idx == torch.arange(32)[None,:,None]).any())
            self.assertTrue((idx.sort(-1).values.diff(dim=-1) > 0).all())
            self.assertTrue(torch.equal(rows.flatten(), torch.arange(3)))

    def test_gradients_and_checkpoint(self):
        self.activate()
        opt = make_optimizer(self.net, self.cfg, torch.device("cpu"))
        ema = FastEMA(self.net, .9)
        hw, std = torch.randn(2, 1, 33, 4, 8, 8)
        y, s, tokens, drop, residuals = f9_batch(self.net, hw, std, 8, self.cfg)
        self.assertEqual(tokens.shape, (32,8,32))
        pred = self.net.forward_from_ref_tokens(tokens, s, torch.randn_like(y), torch.rand(32),
                                                drop_mask=drop, residuals=residuals)
        (pred-y).square().mean().backward()
        for name, p in self.net.paired.named_parameters():
            self.assertGreater(float(p.grad.abs().max()), 0, name)
        opt.step()
        ema.update()
        with tempfile.TemporaryDirectory(dir=".") as path:
            dest = Path(path) / "test.pt"
            save(dest, self.net, self.cfg, self.net.config, LatentStats(torch.zeros(4),torch.ones(4)),
                 43, 1., opt, ema)
            state = torch.load(dest, map_location="cpu", weights_only=False)
            net = E2EDiTFlow(E2EDiTConfig(**state["flow_config"]))
            net.load_state_dict(state["ema"])
            restored = make_optimizer(net, TrainE2EConfig(**state["train_config"]), torch.device("cpu"))
            restored.load_state_dict(state["optimizer"])
            self.assertEqual([p["lr_scale"] for p in restored.param_groups], [.1, 1.])
            self.assertEqual(state["step"], 43)
            self.assertEqual(len(restored.state), len(opt.state))
