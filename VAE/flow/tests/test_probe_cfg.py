import unittest

import numpy as np
import torch

from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow, sample_cfg
from VAE.flow.probe_cfg import sample, schedule
from VAE.flow.cfg_summary import retrieval


class ScheduleTests(unittest.TestCase):
    def test_gallery_matching(self):
        base = np.repeat(np.eye(4)[:,None,:],16,axis=1)
        query = np.concatenate([base,base[:,:8]],axis=1)
        match = retrieval(query,base,True)
        for key in ("all","eight","margin","cos"):
            np.testing.assert_allclose(match[key],1)
        wrong = retrieval(query[[1,0,3,2]],base,False)
        np.testing.assert_allclose(wrong["margin"],-1)
        np.testing.assert_allclose(wrong["all"],0)

    def test_equal_budget_and_reverse(self):
        peak = schedule("peak")
        self.assertEqual(peak[::-1], schedule("reverse"))
        self.assertAlmostEqual(sum(peak), sum(schedule("2")))
        self.assertAlmostEqual(np.argmax(peak)/16, .4, delta=.032)
        self.assertGreater(min(peak), 1.)

    @torch.no_grad()
    def test_matches_production_and_ignores_dropped_tokens(self):
        torch.manual_seed(1234)
        model = E2EDiTFlow(E2EDiTConfig(d_model=32, depth=2, ffn=64, ref_hidden=32, ref_blocks=1)).eval()
        model.head.weight.normal_(std=.1)
        for layer in model.blocks:
            layer.modulation[-1].weight.normal_(std=.1)
        hw, ref = torch.randn(2, 3, 8, 4, 8, 8)
        std = torch.randn(3, 4, 8, 8)
        tokens = model.encode_refs(hw, ref)
        for scale in (1., 2., 3.):
            expected = sample_cfg(model,hw,ref,std,steps=4,cfg_scale=scale,
                                  generator=torch.Generator().manual_seed(771))
            noise = torch.randn(std.shape,generator=torch.Generator().manual_seed(771))
            out = sample(model, noise, std, tokens, schedule(str(scale),4))
            torch.testing.assert_close(out, expected, atol=2e-6, rtol=2e-5)
