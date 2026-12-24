import unittest

import numpy as np
import torch

from VAE.flow.probe_sensitivity import features, jacobian, update
from VAE.flow.probe_directions import directions, fit_shared, rotate, strip, tangent, unit


class Network:
    null_style = torch.zeros(1,1,1,dtype=torch.float64)

    def forward_from_ref_tokens(self, r, s, x, t):
        return .15*x.tanh()+s*.05+r.mean((1,2))[:,None,None,None] - x*t[:,None,None,None]


class Decoder:
    def decode(self, x):
        return torch.nn.functional.interpolate(x.mean(1,keepdim=True),size=64,mode="bilinear").tanh()


class DirectionTests(unittest.TestCase):
    def test_adjoint(self):
        net, vae = Network(), Decoder()
        generator = torch.Generator().manual_seed(471)
        z,s,d = torch.randn(3,2,4,8,8,generator=generator,dtype=torch.float64)
        r = torch.randn(2,32,4,generator=generator,dtype=torch.float64)
        _, f, g = jacobian((net,vae,0.,1.),z,s,r)
        def score(x):
            for j in range(16):
                x = update(net,x,s,r,j)
            return features(vae.decode(x)).numpy()
        np.testing.assert_allclose(f,score(z))
        delta = 1e-6
        fd = (score(z+d*delta)-score(z-d*delta))/(2*delta)
        np.testing.assert_allclose(np.einsum("bkd,bd->bk",g,d.flatten(1).numpy()),
                                   fd,rtol=1e-4,atol=1e-6)

    def test_fixed_radius_and_constraints(self):
        rng = np.random.default_rng(35)
        def batch():
            return dict(g=rng.normal(size=(6,13,256)),z=rng.normal(size=(6,4,8,8)))
        shared=fit_shared(batch())
        data=batch()
        dirs=directions(data,shared,True)
        grad=unit(tangent(data["g"],data["z"]))
        self.assertEqual(dirs.shape,(6,12,256))
        np.testing.assert_allclose(np.linalg.norm(dirs,axis=-1),1.)
        for theta in [-.1,.02]:
            u=rotate(data["z"],dirs,theta).reshape(6,-1,256)
            x=data["z"].reshape(6,1,256)
            np.testing.assert_allclose(np.linalg.norm(u,axis=-1)/np.linalg.norm(x,axis=-1),1.)
            np.testing.assert_allclose((unit(u)*unit(x)).sum(-1),np.cos(theta))
        for i in (1,3):
            np.testing.assert_allclose((grad[:,3:]*dirs[:,i:i+1]).sum(-1),0.,atol=1e-10)
        for i in (4,10,11):
            np.testing.assert_allclose((grad[:,:3]*dirs[:,i:i+1]).sum(-1),0.,atol=1e-10)
        # Changing all local gradients cannot influence held-out shared directions.
        data["g"] = batch()["g"]
        alt=directions(data,shared,True)
        np.testing.assert_allclose(dirs[:,5:8],alt[:,5:8])

    def test_dependent_rows(self):
        a=np.array([[1.,0,0],[1.,0,0]])
        np.testing.assert_allclose(strip(np.ones(3),a),[0,1,1],atol=1e-12)
