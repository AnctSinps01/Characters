"""CPU checks for the 9.45M f9 scratch preset."""

from contextlib import redirect_stderr
from dataclasses import asdict
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow, sample_memory
from VAE.flow.train_e2e import TrainE2EConfig, parse_args as parse_e2e_args
from VAE.flow.train_f9_small import parse_args
from VAE.flow import train_e2e as tr


def flow_config(args):
    return E2EDiTConfig(paired_local=True, **{
        k: getattr(args, k) for k in E2EDiTConfig.__dataclass_fields__ if hasattr(args, k)
    })


class SmallF9Tests(unittest.TestCase):
    def test_local_only_preset(self):
        flags = ["--noaug-precompute", "--benchmark-first", "100"]
        base = parse_args(flags + ["--no-local-null"])
        args = parse_args(flags + ["--local-only"])
        self.assertEqual(vars(args), {**vars(base), "local_only": True, "local_dropout": 0.,
                                     "output": "runs/flow/f9/small-noaug-local16-only"})
        net = E2EDiTFlow(flow_config(args))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 8_278_660)
        self.assertEqual(net.paired.blocks, (0, 4, 8))
        for name in net.state_dict():
            for unused in ("null_style", "null_score", "style_mlp", "ref_encoder.proj", "ref_qkv", "ref_out"):
                self.assertNotIn(unused, name)
        train = {k: getattr(args, k) for k in TrainE2EConfig.__dataclass_fields__}
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "last.pt"
            torch.save(dict(train_config=train, flow_config=asdict(net.config), step=5000,
                            model={}, ema={}, optimizer={}, latent_stats={}), path)
            resumed = parse_args(["--resume", str(path)])
            self.assertTrue(resumed.local_only and resumed.no_local_null)
            self.assertEqual(resumed.local_dropout, 0.)

    def test_local_only_conditioning_and_cfg(self):
        torch.manual_seed(30)
        net = E2EDiTFlow(E2EDiTConfig(depth=9, d_model=32, heads=4, ffn=64, ref_hidden=32, ref_blocks=1,
                                      paired_local=True, no_local_null=True, local_only=True))
        for p in net.parameters():
            if p.ndim == 2 and not p.detach().any():
                torch.nn.init.normal_(p, std=.04)
        hw, std = torch.randn(2, 2, 32, 4, 8, 8)
        target, x = torch.randn(2, 2, 4, 8, 8)
        t = torch.zeros(2)
        for n in (8, 16, 32):
            memory = net.encode_memory(hw[:, :n], std[:, :n])
            self.assertIsNone(memory[0])
            for item in memory[1:]:
                self.assertEqual(item.shape, (2, n, 16, 128))
        drop = torch.ones(2, dtype=torch.bool)
        u = net(hw, std, target, x, t, drop_mask=drop)
        torch.testing.assert_close(u, net(-hw, -std, target, x, t, drop_mask=drop))
        c = net(hw, std, target, x, t)
        self.assertFalse(torch.allclose(c, net(-hw, std, target, x, t)))
        torch.testing.assert_close(sample_memory(net, memory, target, x, steps=1), x + 2*c - u)
        torch.testing.assert_close(sample_memory(net, memory, target, x, steps=1, local_mode="off"), x + u)
        mask = torch.arange(32)[None].expand(2, -1) < 8
        torch.testing.assert_close(sample_memory(net, memory, target, x, steps=1, ref_mask=mask, cfg_scale=1),
                                   x + net(hw[:, :8], std[:, :8], target, x, t))
        cfg = TrainE2EConfig(f9_scratch=True, local_only=True, no_local_null=True, local_dropout=0.)
        hw, std = torch.randn(2, 1, 33, 4, 8, 8)
        y, s, tokens, drop, res = tr.f9_batch(net, hw, std, 32, cfg)
        self.assertIsNone(tokens)
        content = net.paired.standard(s).flatten(2).transpose(1, 2)
        for i, layer in zip(net.paired.blocks, net.paired.content_out):
            torch.testing.assert_close(res[i][drop], layer(content)[drop])
            self.assertTrue(((res[i] - layer(content))[~drop].abs().sum((1, 2)) > 0).all())
        pred = net.forward_from_ref_tokens(tokens, s, y, torch.rand(len(y)), drop_mask=drop, residuals=res)
        pred.square().mean().backward()
        for layer in (net.ref_encoder.trunk[0], net.paired.query, net.paired.key, net.paired.value,
                      *net.paired.local_out):
            self.assertGreater(layer.weight.grad.abs().max().item(), 0)

    def test_real_keys_only(self):
        flags = ["--noaug-precompute", "--benchmark-first", "100"]
        base = parse_args(flags)
        args = parse_args(flags + ["--no-local-null"])
        self.assertEqual(vars(args), {**vars(base), "no_local_null": True,
                                     "output": "runs/flow/f9/small-noaug-no-local-null"})
        net = E2EDiTFlow(flow_config(args))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 9_451_780)
        self.assertNotIn("paired.null_score", net.state_dict())
        self.assertIn("null_style", net.state_dict())
        standard = torch.randn(2, 4, 8, 8)
        keys = torch.randn(2, 2, 16, 128, requires_grad=True)
        values = torch.ones_like(keys)
        _, full = net.paired.read(standard, keys, values, None)
        torch.testing.assert_close(full, torch.ones_like(full))
        values[:, 1] = 5
        mask = torch.tensor([[True, False], [False, False]])
        _, masked = net.paired.read(standard, keys, values, mask)
        torch.testing.assert_close(masked[0], torch.ones_like(masked[0]))
        torch.testing.assert_close(masked[1], torch.zeros_like(masked[1]))
        _, local = net.paired.read(standard, keys, values, None)
        (masked.sum() + local.sum()).backward()
        self.assertTrue(torch.isfinite(keys.grad).all() and keys.grad.abs().max() > 0)

    def test_precomputed_preset(self):
        args = parse_args(["--noaug-precompute", "--benchmark-first", "100"])
        self.assertEqual((args.steps, args.bench_steps, args.benchmark_first), (1_000_000, 0, 100))
        self.assertTrue(args.gpu_cache and args.f9_scratch)
        self.assertEqual(args.p_aug, 0.0)
        self.assertEqual(args.output, "runs/flow/f9/small-noaug")
        self.assertEqual(parse_args(["--noaug-precompute", "--output", "runs/custom"]).output, "runs/custom")
        with redirect_stderr(StringIO()):
            for flags in (["--resume", "old.pt"], ["--overfit-steps", "1"], ["--device", "cpu"]):
                with self.assertRaises(SystemExit):
                    parse_args(["--noaug-precompute", *flags])

    def test_cached_step_skips_images_and_vae(self):
        device = torch.device("cpu")
        cfg = TrainE2EConfig(f9_scratch=True, writers_per_batch=1, chars_per_writer=32,
                             gpu_cache=True, p_aug=0., backbone_scale=1.)
        model = E2EDiTFlow(E2EDiTConfig(depth=1, d_model=32, heads=4, ffn=64, ref_hidden=32,
                                         ref_blocks=1, paired_local=True))
        images = torch.randint(256, (35, 64, 64), dtype=torch.uint8)
        data = SimpleNamespace(images=images, images_np=images.numpy(), labels=torch.arange(35),
                               num_writers=1, starts=torch.tensor([0]), lengths=torch.tensor([35]),
                               max_len=35, col_index=torch.arange(35)[None])
        vae = SimpleNamespace(encode=lambda x: (x[:, :, ::8, ::8].expand(-1, 4, -1, -1), None))
        cached = tr.preencode_train_latents(vae, data, device, False)
        expected = vae.encode(images[:, None].float().mul(1 / 127.5).sub(1))[0].half()
        torch.testing.assert_close(cached, expected)
        gen = torch.Generator().manual_seed(7)
        _, labels, idx = tr.sample_grid_batch(data, 1, 33, device, generator=gen, ordered_draw=True)
        data.images = data.images_np = None
        no_images, labs, ids = tr.sample_grid_batch(data, 1, 33, device, generator=gen.manual_seed(7),
                                                    ordered_draw=True, include_images=False)
        self.assertIsNone(no_images)
        torch.testing.assert_close(labs, labels)
        torch.testing.assert_close(ids, idx)
        loss, grad = tr._train_step(
            model, None, data, torch.randn(35, 4, 8, 8), torch.zeros(1, 4, 1, 1), torch.ones(1, 4, 1, 1),
            tr.PseudoWriterAugConfig(p_aug=0.), cfg, tr.make_optimizer(model, cfg, device),
            tr.FastEMA(model, .999), None, device, False, cached_latents=cached)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(grad))

    def test_only_width_changes(self):
        base = parse_e2e_args(f9=True, argv=["--from-scratch"])
        small = parse_args([])
        self.assertEqual(vars(small), {
            **vars(base), "d_model": 128, "heads": 4, "ffn": 512, "output": "runs/flow/f9/small",
        })
        self.assertEqual((small.depth, small.ref_hidden, small.steps), (16, 256, 1_000_000))
        self.assertTrue(small.f9_scratch and not small.f9_init)
        self.assertEqual(parse_args(["--output", "runs/custom"]).output, "runs/custom")

    def test_model_and_references(self):
        net = E2EDiTFlow(flow_config(parse_args([])))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 9_451_784)
        self.assertEqual(net.paired.blocks, (0, 4, 8))
        # Activate zero-initialized projections to exercise both reference paths.
        for p in net.parameters():
            if p.ndim == 2 and not p.detach().any():
                torch.nn.init.normal_(p, std=.01)
        target, x = torch.randn(2, 1, 4, 8, 8)
        hw, std = torch.randn(2, 1, 32, 4, 8, 8)
        for n in (8, 16, 32):
            net.zero_grad(set_to_none=True)
            pred = net(hw[:, :n], std[:, :n], target, x, torch.tensor([.5]))
            self.assertEqual(pred.shape, x.shape)
            self.assertTrue(torch.isfinite(pred).all())
            pred.square().mean().backward()
            for layer in (net.blocks[-1].spatial_out, net.paired.value, *net.paired.local_out):
                self.assertGreater(layer.weight.grad.abs().max().item(), 0)

    def test_resume_metadata(self):
        small = parse_args([])
        train = {k: getattr(small, k) for k in TrainE2EConfig.__dataclass_fields__}
        flow = asdict(flow_config(small))
        # Only metadata is needed for the entry point. The shared f9 tests
        # cover weight, EMA and optimizer serialization.
        ck = dict(train_config=train, flow_config=flow, step=5000, model={}, ema={},
                  optimizer={}, latent_stats={})
        with tempfile.TemporaryDirectory(dir=".") as folder, redirect_stderr(StringIO()):
            path = Path(folder) / "last.pt"
            argv = ["--resume", str(path)]
            torch.save(ck, path)
            args = parse_args(argv)
            self.assertFalse(args.f9_scratch or args.f9_init)
            self.assertEqual(Path(args.output), path.parent)
            self.assertEqual(Path(args.resume), path)
            for enabled in (True, False):
                for meta in (train, flow):
                    if enabled:
                        meta["no_local_null"] = True
                    else:
                        meta.pop("no_local_null", None)  # older checkpoint
                torch.save(ck, path)
                self.assertEqual(parse_args(argv).no_local_null, enabled)
            for extra in (["--output", "runs/new"], ["--bench-steps", "1"], ["--from-scratch"]):
                with self.assertRaises(SystemExit):
                    parse_args(argv + extra)
            for wrong in ({"ema": {}}, dict(ck, flow_config=dict(flow, d_model=256)),
                          dict(ck, train_config=dict(train, f9_scratch=False))):
                torch.save(wrong, path)
                with self.assertRaises(SystemExit):
                    parse_args(argv)
