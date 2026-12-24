"""Protect the meaning of each condition in the reference-count ablation."""
import unittest

import torch

from VAE.flow.cross_summary import factorial
from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow
from VAE.flow.probe_cfg import sample
from VAE.flow.probe_cross import ALL_CASES, conditional, solve
from VAE.flow.probe_cross_count import decompose
from VAE.flow.probe_cross_mass import adjust_reference_mass


class CrossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(311)
        cfg = E2EDiTConfig(d_model=32, ffn=64, depth=2, ref_hidden=32, ref_blocks=1)
        self.net = E2EDiTFlow(cfg).eval()
        with torch.no_grad():
            self.net.head.weight.normal_(std=.1)
            for block in self.net.blocks:
                block.modulation[-1].weight.normal_(std=.1)
        self.x, self.std = torch.randn(2, 3, 4, 8, 8)
        self.refs = torch.randn(3, 16, 32)
        self.t = torch.tensor([.1, .4, .8])

    @torch.no_grad()
    def test_baselines(self):
        for key, r in [("A0", self.refs[:,:8]), ("A1", self.refs[:,8:]), ("B", self.refs)]:
            target = sample(self.net, self.x, self.std, r, [2.]*4)
            torch.testing.assert_close(solve(self.net,self.x,self.std,self.refs,key,4),target)

    @torch.no_grad()
    def test_swaps(self):
        def run(key, r):
            return conditional(self.net,self.x,self.std,self.t,r,key)
        for key in ("A","C","D"):
            torch.testing.assert_close(run(key+"0",self.refs),run(key+"1",self.refs.roll(8,1)))
        for key in ("B","E"):
            torch.testing.assert_close(run(key,self.refs),run(key,self.refs.roll(8,1)))
        # Alter the unused half but keep the mean. A and C should be invariant.
        different = self.refs.clone()
        # A constant shift in all channels would disappear under LayerNorm.
        different[:,8,0] += 10
        different[:,9,0] -= 10
        for key in ("A0","C0"):
            torch.testing.assert_close(run(key,different),run(key,self.refs))
        for key in ("D0","B"):
            self.assertFalse(torch.allclose(run(key,different),run(key,self.refs)))
        self.assertFalse(self.net.style_mlp._forward_pre_hooks)

    @torch.no_grad()
    def test_velocity_ensemble(self):
        x = self.x
        for j in range(4):
            t = x.new_full((len(x),),j/4)
            v = [self.net.forward_from_ref_tokens(r,self.std,x,t)
                 for r in self.refs.chunk(2,dim=1)]
            u = self.net.forward_from_ref_tokens(self.net.null_style.expand(3,1,-1),self.std,x,t)
            x = x + (v[0]+v[1]-u)/4
        actual = solve(self.net,self.x,self.std,self.refs,"E",4)
        torch.testing.assert_close(x,actual,atol=1e-6,rtol=1e-5)
        ends = [solve(self.net,self.x,self.std,self.refs,key,4) for key in ("A0","A1")]
        self.assertFalse(torch.allclose(actual,(ends[0]+ends[1])/2))

    @torch.no_grad()
    def test_global_uses_selected_half(self):
        for key in ALL_CASES:
            if key=="E":
                continue
            selected = []
            h = self.net.style_mlp[0].register_forward_pre_hook(lambda mod,args: selected.append(args[0]))
            try:
                conditional(self.net,self.x,self.std,self.t,self.refs,key)
            finally:
                h.remove()
            g = self.refs if key[0] in ("B","C") else self.refs.chunk(2,1)[int(key[1])]
            torch.testing.assert_close(selected[0],g.mean(1))

    @torch.no_grad()
    def test_duplicate_reference_control(self):
        same = self.refs[:,:8].repeat(1,2,1)
        full = conditional(self.net,self.x,self.std,self.t,same,"B")
        parts = decompose(self.net,self.x,self.std,self.t,same,full)
        # Identical halves give the same global condition and no diversity term.
        torch.testing.assert_close(parts[:,0],parts[:,2])
        self.assertGreater(parts[:,2].min().item(),0.)
        self.assertLess(parts[:,[1,3]].max().item(),1e-10)
        full = conditional(self.net,self.x,self.std,self.t,self.refs,"B")
        parts = decompose(self.net,self.x,self.std,self.t,self.refs,full)
        torch.testing.assert_close(parts[:,0],parts[:,4:].sum(1))

    def test_factorial_contrasts(self):
        effects = factorial(dict(A=10, B=13, C=11, D=12))
        self.assertEqual(effects,{"attention":2, "global":1, "interaction":0})

    @torch.no_grad()
    def test_log_two_restores_duplicate_equivalence(self):
        native = torch.nn.functional.scaled_dot_product_attention
        same = self.refs[:,:8].repeat(1,2,1)
        base = conditional(self.net,self.x,self.std,self.t,same,"A0")
        with adjust_reference_mass():
            corrected = conditional(self.net,self.x,self.std,self.t,same,"B")
        torch.testing.assert_close(base,corrected,atol=2e-6,rtol=1e-5)
        self.assertIs(native,torch.nn.functional.scaled_dot_product_attention)
