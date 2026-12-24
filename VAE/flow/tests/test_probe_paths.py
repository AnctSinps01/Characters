import unittest

import numpy as np
import torch
from torch.nn import functional as F

from VAE.flow.paths_summary import effects
from VAE.flow.probe_mass_grid import reference_bias
from VAE.flow.probe_paths import MODES, route
from VAE.flow.probe_paths_layers import layer_route
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow
from VAE.flow.probe_cfg import sample


class PathTest(unittest.TestCase):
    def test_queries_and_trace(self):
        n = 32
        q = torch.zeros(2, 3, n+64, 8)
        v = torch.zeros_like(q)
        v[..., :n, :] = 1
        mask = torch.ones(2, 1, 1, n+64, dtype=torch.bool)
        native = F.scaled_dot_product_attention
        for mode in MODES:
            trace = []
            with route(n, mode, trace):
                a = F.scaled_dot_product_attention(q, q, v, attn_mask=mask)
                u = q[..., :65, :]
                F.scaled_dot_product_attention(u, u, u)
            self.assertEqual(len(trace), 1)
            self.assertIs(native, F.scaled_dot_product_attention)
            for j, rows in enumerate((a[..., n:, :], a[..., :n, :])):
                p = 1/9 if mode in ("both", ("image", "ref")[j]) else 1/3
                torch.testing.assert_close(rows, torch.full_like(rows, p))
                torch.testing.assert_close(trace[0][j], torch.full_like(trace[0][j], p))

    def test_mask_and_full_replay(self):
        g = torch.Generator().manual_seed(67)
        for n in (8, 16, 32):
            q, k, v = torch.randn(3, 2, 2, n+64, 8, generator=g)
            mask = torch.ones(2, 1, 1, n+64, dtype=torch.bool)
            mask[0, ..., 1] = False
            with reference_bias(n, 1):
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            with route(n, "both"):
                actual = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            torch.testing.assert_close(actual, expected)

    def test_paired_decomposition(self):
        y = dict(raw=np.array([2., 3.]), image=np.array([5., 4.]),
                 ref=np.array([4., 4.]), both=np.array([8., 3.]))
        d = effects(y)
        np.testing.assert_allclose(d["interaction"], [1, -2])
        np.testing.assert_allclose(d["image"]+d["ref"], d["both"])

    @torch.no_grad()
    def test_block_selection(self):
        torch.manual_seed(823)
        net = E2EDiTFlow(E2EDiTConfig(depth=3, d_model=32, ffn=64, ref_hidden=32, ref_blocks=1)).eval()
        net.head.weight.normal_(std=.1)
        for block in net.blocks:
            block.modulation[-1].weight.normal_(std=.1)
        x, s = torch.randn(2, 2, 4, 8, 8)
        refs = torch.randn(2, 32, 32)
        def run():
            return sample(net, x, s, refs, [2., 2.])
        original = run()
        with route(32, "both"):
            expected = run()
        with layer_route(net, "both", "both"):
            torch.testing.assert_close(run(), expected)
        with layer_route(net, "raw", "ref"):
            # The third block is last. Its updated references never feed the output.
            torch.testing.assert_close(run(), original)
        with layer_route(net, "both", "raw"):
            self.assertFalse(torch.allclose(run(), original))
        torch.testing.assert_close(run(), original)
