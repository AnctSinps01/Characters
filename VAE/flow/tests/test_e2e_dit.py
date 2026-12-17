"""Tests for pseudo-writer augmentation, E2EDiTFlow, CFG sampling, and FastEMA."""

import unittest

import torch

from VAE.flow.aug import PseudoWriterAugConfig, apply_pseudo_writer_aug
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow, sample_cfg
from VAE.flow.train_e2e import FastEMA


class E2EDiTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = E2EDiTConfig(
            depth=2, d_model=32, heads=4, ffn=64, time_dim=32, ref_hidden=32, ref_blocks=2
        )
        self.model = E2EDiTFlow(self.config)
        self.ref_hw = torch.randn(2, 3, 4, 8, 8)
        self.ref_std = torch.randn(2, 3, 4, 8, 8)
        self.standard = torch.randn(2, 4, 8, 8)
        self.x_t = torch.randn(2, 4, 8, 8)
        self.t = torch.rand(2)
        self.ref_mask = torch.tensor([[True, True, False], [True, True, True]])

    def test_default_param_count_exceeds_5m(self):
        default_model = E2EDiTFlow(E2EDiTConfig())
        params = sum(p.numel() for p in default_model.parameters())
        self.assertGreater(params, 5_000_000)

    def test_shapes_and_zero_initial_velocity(self):
        out = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
        self.assertEqual(out.shape, (2, 4, 8, 8))
        self.assertLess(out.abs().max().item(), 1e-6)
        sampled = sample_cfg(self.model, self.ref_hw, self.ref_std, self.standard, steps=3,
                             ref_mask=self.ref_mask, cfg_scale=2.0)
        self.assertEqual(sampled.shape, (2, 4, 8, 8))

    def test_variable_reference_counts_and_padding_mask(self):
        out_a = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
        # Corrupt masked slot in row 0 and append extra masked padding.
        hw_pad = self.ref_hw.clone()
        std_pad = self.ref_std.clone()
        hw_pad[0, 2] = 99.0
        std_pad[0, 2] = -77.0
        hw_pad = torch.cat([hw_pad, torch.randn(2, 2, 4, 8, 8) * 10], dim=1)
        std_pad = torch.cat([std_pad, torch.randn(2, 2, 4, 8, 8) * 10], dim=1)
        mask_pad = torch.cat([self.ref_mask, torch.zeros(2, 2, dtype=torch.bool)], dim=1)
        out_b = self.model(hw_pad, std_pad, self.standard, self.x_t, self.t, mask_pad)
        self.assertLess((out_a - out_b).abs().max().item(), 1e-5)

        for count in (1, 5):
            r_hw = torch.randn(2, count, 4, 8, 8)
            r_std = torch.randn(2, count, 4, 8, 8)
            out_c = self.model(r_hw, r_std, self.standard, self.x_t, self.t)
            self.assertEqual(out_c.shape, (2, 4, 8, 8))

    def test_encode_refs_matches_direct_forward(self):
        # Train a couple steps first so head/modulation are non-zero.
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        for _ in range(3):
            opt.zero_grad()
            pred = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
            (pred - self.x_t).square().mean().backward()
            opt.step()

        self.model.eval()
        direct = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
        tokens = self.model.encode_refs(self.ref_hw, self.ref_std)
        gathered = self.model.forward_from_ref_tokens(
            tokens, self.standard, self.x_t, self.t, ref_mask=self.ref_mask
        )
        self.assertLess((direct - gathered).abs().max().item(), 1e-5)

    def test_drop_mask_and_cfg_identities(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        for _ in range(3):
            opt.zero_grad()
            pred = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
            (pred - self.x_t).square().mean().backward()
            opt.step()
        self.model.eval()

        # Dropped rows must ignore reference contents completely.
        drop_mask = torch.tensor([True, False])
        alt_hw = self.ref_hw.clone()
        alt_hw[0] = torch.randn_like(alt_hw[0]) * 50.0
        out_1 = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask, drop_mask)
        out_2 = self.model(alt_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask, drop_mask)
        self.assertLess((out_1 - out_2).abs().max().item(), 1e-5)

        # cfg_scale=1.0 matches conditional Euler; cfg_scale=0.0 matches unconditional Euler.
        g_a = torch.Generator().manual_seed(7)
        s_cfg1 = sample_cfg(self.model, self.ref_hw, self.ref_std, self.standard, steps=4,
                            ref_mask=self.ref_mask, cfg_scale=1.0, generator=g_a)
        g_b = torch.Generator().manual_seed(7)
        x = torch.randn(self.standard.shape, generator=g_b)
        ref_tok = self.model.encode_refs(self.ref_hw, self.ref_std)
        for idx in range(4):
            cur = torch.full((2,), idx / 4.0)
            x = x + 0.25 * self.model.forward_from_ref_tokens(ref_tok, self.standard, x, cur, self.ref_mask)
        self.assertLess((s_cfg1 - x).abs().max().item(), 1e-5)

        g_c = torch.Generator().manual_seed(7)
        s_cfg0 = sample_cfg(self.model, self.ref_hw, self.ref_std, self.standard, steps=4,
                            ref_mask=self.ref_mask, cfg_scale=0.0, generator=g_c)
        g_d = torch.Generator().manual_seed(7)
        x0 = torch.randn(self.standard.shape, generator=g_d)
        all_drop = torch.ones(2, dtype=torch.bool)
        for idx in range(4):
            cur = torch.full((2,), idx / 4.0)
            x0 = x0 + 0.25 * self.model.forward_from_ref_tokens(
                ref_tok, self.standard, x0, cur, self.ref_mask, drop_mask=all_drop
            )
        self.assertLess((s_cfg0 - x0).abs().max().item(), 1e-5)

    def test_gradients_reach_ref_encoder_style_mlp_and_blocks(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        # Step 1: non-zero gradients reach head/modulation; step 2: gradients flow upstream.
        for _ in range(2):
            opt.zero_grad()
            pred = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
            (pred - self.x_t).square().mean().backward()
            opt.step()

        opt.zero_grad()
        pred = self.model(self.ref_hw, self.ref_std, self.standard, self.x_t, self.t, self.ref_mask)
        (pred - self.x_t).square().mean().backward()
        self.assertGreater(self.model.ref_encoder.trunk[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.model.style_mlp[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.model.blocks[0].spatial_qkv.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.model.blocks[0].ref_qkv.weight.grad.abs().sum().item(), 0.0)

    def test_pseudo_writer_aug(self):
        # White background (+1) with a centered black square (-1).
        imgs = torch.ones(4, 3, 1, 64, 64)
        imgs[:, :, :, 24:40, 24:40] = -1.0

        # p_aug=0 must be an exact identity.
        id_out = apply_pseudo_writer_aug(imgs, PseudoWriterAugConfig(p_aug=0.0))
        self.assertTrue(torch.equal(id_out, imgs))

        # p_aug=1: bounds [-1, 1], white borders (+1.0), and same transform across chars of a writer.
        identical_chars = imgs[:, :1].expand(4, 3, 1, 64, 64).clone()
        aug_out = apply_pseudo_writer_aug(
            identical_chars, PseudoWriterAugConfig(p_aug=1.0), generator=torch.Generator().manual_seed(42)
        )
        self.assertGreaterEqual(aug_out.min().item(), -1.0)
        self.assertLessEqual(aug_out.max().item(), 1.0)
        self.assertAlmostEqual(aug_out[:, :, :, 0, :].min().item(), 1.0, places=5)
        self.assertAlmostEqual(aug_out[:, :, :, -1, :].min().item(), 1.0, places=5)
        self.assertAlmostEqual(aug_out[:, :, :, :, 0].min().item(), 1.0, places=5)
        self.assertAlmostEqual(aug_out[:, :, :, :, -1].min().item(), 1.0, places=5)
        # All 3 chars of each writer received the exact same transform.
        self.assertLess((aug_out[:, 0] - aug_out[:, 1]).abs().max().item(), 1e-6)
        self.assertLess((aug_out[:, 0] - aug_out[:, 2]).abs().max().item(), 1e-6)
        # Different writers received different transforms.
        self.assertGreater((aug_out[0, 0] - aug_out[1, 0]).abs().max().item(), 0.1)

    def test_fast_ema_matches_scalar_ema(self):
        ema = FastEMA(self.model, decay=0.9)
        ref_shadow = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        for _ in range(5):
            with torch.no_grad():
                for p in self.model.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            ema.update()
            for k, v in self.model.state_dict().items():
                if v.is_floating_point():
                    ref_shadow[k].mul_(0.9).add_(v, alpha=0.1)
                else:
                    ref_shadow[k].copy_(v)
        for k in ref_shadow:
            self.assertLess((ema.shadow[k] - ref_shadow[k]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
