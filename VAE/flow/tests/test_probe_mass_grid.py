"""Checks for fixed-reference, single-process attention-mass diagnostics."""
import unittest

import torch
from torch.nn import functional as F

from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow
from VAE.flow.probe_cfg import sample
from VAE.flow.probe_mass_grid import CASES, reference_bias


class ReferenceMassTests(unittest.TestCase):
    def test_effective_reference_count(self):
        # Identical logits: assigning value 1 to reference keys measures their mass.
        native = F.scaled_dot_product_attention
        for n in (8,16,32):
            for alpha in (0.,.5,1.):
                q = torch.zeros(1,1,1,4)
                k = torch.zeros(1,1,n+64,4)
                v = torch.zeros_like(k)
                v[:,:,:n] = 1.
                mask = torch.ones(1,1,1,n+64,dtype=torch.bool)
                with reference_bias(n,alpha):
                    out = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
                equivalent = n*(8/n)**alpha
                torch.testing.assert_close(out,torch.full_like(out,equivalent/(equivalent+64)))
                self.assertIs(F.scaled_dot_product_attention,native)

    @torch.no_grad()
    def test_exact_repeats_match_8_ref_euler(self):
        torch.manual_seed(341)
        config = E2EDiTConfig(d_model=32,depth=2,ffn=64,ref_hidden=32,ref_blocks=1)
        net = E2EDiTFlow(config).eval()
        net.head.weight.normal_(std=.12)
        for block in net.blocks:
            block.modulation[-1].weight.normal_(std=.1)
        r = torch.randn(3,8,32)
        x,std = torch.randn(2,3,4,8,8)
        expected = sample(net,x,std,r,[2.]*4)
        for repeat in (2,4):
            rr = r.repeat(1,repeat,1)
            with reference_bias(rr.size(1),1.):
                out = sample(net,x,std,rr,[2.]*4)
            torch.testing.assert_close(out,expected,atol=5e-6,rtol=1e-5)
            self.assertFalse(torch.allclose(sample(net,x,std,rr,[2.]*4),expected))

    def test_exception_and_null_branch(self):
        native = F.scaled_dot_product_attention
        x = torch.randn(1,1,65,8)
        expected = native(x,x,x)
        with self.assertRaises(RuntimeError):
            with reference_bias(32,.5):
                torch.testing.assert_close(F.scaled_dot_product_attention(x,x,x),expected)
                raise RuntimeError("deliberate interruption")
        self.assertIs(F.scaled_dot_product_attention,native)

    def test_grid_coverage(self):
        self.assertEqual(len(set(CASES)),7)
        self.assertEqual(sum(4*(32//n)*2*576 for n,alpha in CASES),59904)
