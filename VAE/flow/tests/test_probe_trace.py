import unittest

import torch

from VAE.flow.probe_cfg import sample
from VAE.flow.probe_trace import scale_noise, trajectory
from VAE.flow.probe_trace_swap import continue_from, mix


class Dummy:
    null_style = torch.zeros(1, 1, 1)

    def forward_from_ref_tokens(self,r,s,x,t):
        return s + r.mean((1,2))[:,None,None,None] - x*(1+t[:,None,None,None])


class TraceTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(123)
        self.x, self.s = torch.randn(2, 4, 4, 8, 8, generator=g)
        self.r = torch.ones(4,32,1)
        self.net = Dummy()

    def test_consistent_euler_and_endpoint(self):
        out = trajectory(self.net,self.x,self.s,self.r,16)
        end = sample(self.net,self.x,self.s,self.r,[2.]*16)
        torch.testing.assert_close(out["state"][:,-1],end)
        torch.testing.assert_close(out["forecast"][:,-1],end)
        torch.testing.assert_close(out["forecast"],2*out["cond"]-out["null"])
        for k in (0,1,5,14,15):
            x = self.x if k == 0 else out["state"][:,k-1]
            z = mix(x,out["forecast"][:,k],k/16,torch.arange(len(x)))
            torch.testing.assert_close(z,x)
            torch.testing.assert_close(continue_from(self.net,z,self.s,self.r,k),end)

    def test_swap_preserves_requested_terms(self):
        donor = torch.tensor([1,0,3,2])
        for t in (0.,.375,.9375):
            x = self.s*t+self.x*(1-t)
            y = mix(x,self.s,t,donor)
            torch.testing.assert_close(y,self.s*t+self.x[donor]*(1-t))

    def test_norm_only(self):
        z = scale_noise(self.x,"unit")
        torch.testing.assert_close(z.square().mean((1,2,3)),torch.ones(4))
        torch.testing.assert_close(z*self.x.square().mean((1,2,3),keepdim=True).sqrt(),self.x)
        torch.testing.assert_close(scale_noise(self.x,"0"),torch.zeros_like(self.x))
        torch.testing.assert_close(scale_noise(self.x,"1"),self.x)
