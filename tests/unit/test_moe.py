import pytest

pytestmark = pytest.mark.cpu

import unittest
import torch
from minimoe.models.transformer import Config, MoE

class TestMoE(unittest.TestCase):
    def test_sparse_matches_reference(self):
        torch.manual_seed(7)
        for k in (1, 2, 4):
            m=MoE(Config(dim=16,hidden=32,experts=4,top_k=k))
            x=torch.randn(2,5,16,requires_grad=True)
            y,aux,z,load=m(x)
            p=m.router(x).float().softmax(-1)
            w,idx=p.topk(k,-1)
            if k>1: w=w/w.sum(-1,keepdim=True)
            gates=torch.zeros_like(p).scatter(-1,idx,w)
            ref=sum(e(x)*gates[...,i,None] for i,e in enumerate(m.experts))
            torch.testing.assert_close(y,ref)
            self.assertAlmostEqual(load.sum().item(),1.,places=6)
            self.assertTrue(torch.isfinite(z))
            y.square().mean().backward()
            self.assertGreater(m.router.weight.grad.abs().sum().item(),0)
