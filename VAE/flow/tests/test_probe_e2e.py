import unittest

import numpy as np
import torch

from VAE.flow.e2e_dit import E2EDiTConfig, E2EDiTFlow
from VAE.flow.probe_e2e import conditions, predict, select_panel
from VAE.flow.probe_summary import interval, writer_scores


class ProbeTests(unittest.TestCase):
    def test_crossed_forward_and_condition_symmetry(self):
        torch.manual_seed(13)
        m = E2EDiTFlow(E2EDiTConfig(d_model=32, ffn=64, ref_hidden=32, ref_blocks=1, depth=2))
        with torch.no_grad():
            m.head.weight.normal_()
            for b in m.blocks:
                b.modulation[-1].weight.normal_(0, .1)
        x = torch.randn(2, 4, 8, 8).repeat_interleave(2, 0)
        t = torch.full((4,), 0.4)
        a = torch.randn(4, 1, 8, 32)
        paths = conditions({"correct": a})
        def run(name):
            tok, glob, drop = paths[name]
            return predict(m, x, x, t, tok[:,0], glob[:,0] if glob is not None else None, drop)
        torch.testing.assert_close(run("correct"), predict(m, x, x, t, a[:,0], a[:,0]))
        torch.testing.assert_close(run("attn_B"), run("adaln_B")[[1,0,3,2]])
        self.assertFalse(torch.allclose(run("correct"), run("attn_B")))
        torch.testing.assert_close(run("null"), run("null")[[1,0,3,2]])
        self.assertFalse(m.style_mlp._forward_pre_hooks)

    def test_target_and_alternate_panels_disjoint(self):
        class Store:
            fingerprint = "example"
            writers = [{"id": str(i), "split": "train" if i<2 else "val",
                        "source": "gnt", "labels": list(range(32))} for i in range(4)]
            standards = np.zeros((32,64,64), np.uint8)
            characters = list(range(32))
            def writer_images(self, writer):
                return self.standards
        _, _, sets, meta = select_panel(Store(), np.random.default_rng(17), 2, 4, 24, "gnt")
        self.assertFalse(set(meta["targets"]) & set(meta["pool"]))
        for a, b in zip(sets["correct"], sets["alternate"]):
            self.assertEqual(len(set(a) | set(b)), 16)

    def test_retrieval_and_pair_bootstrap(self):
        ids = np.repeat(np.eye(4)[:,None], 6, axis=1)
        self.assertEqual(writer_scores(ids, ids), [1, 0, 1])
        self.assertEqual(writer_scores(ids[[1,0,3,2]], ids), [0, 1, -1])
        self.assertEqual(interval(np.array([1., -1., 2., -2.])), [0.,0.,0.])
