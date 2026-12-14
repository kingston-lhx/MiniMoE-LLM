import pytest

pytestmark = pytest.mark.cpu

import unittest,torch
from minimoe.models.transformer import Config,LM
class TestModel(unittest.TestCase):
    def test_all(self):
        torch.manual_seed(42)
        for moe in [False,True]:
            c=Config(vocab_size=128,dim=32,layers=2,heads=4,kv_heads=2,hidden=64,context=32,experts=4,moe=moe,backend='manual'); m=LM(c); x=torch.randint(128,(2,10)); y=torch.randint(128,(2,10)); r=m(x,y); r['loss'].backward(); self.assertTrue(torch.isfinite(r['loss'])); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            with torch.no_grad():
                full=m(x)['logits']; p=m(x[:,:5],cache=True); q=m(x[:,5:7],past=p['past'],cache=True); z=m(x[:,7:],past=q['past'],cache=True); torch.testing.assert_close(torch.cat([p['logits'],q['logits'],z['logits']],1),full,atol=2e-6,rtol=1e-4)
                changed=x.clone(); changed[:,6:]=torch.randint(128,(2,4)); torch.testing.assert_close(m(changed)['logits'][:,:6],full[:,:6]); c.backend='sdpa'; torch.testing.assert_close(m(x)['logits'],full,atol=2e-6,rtol=1e-4)
                if moe: self.assertAlmostEqual(r['counts'][0].sum().item(),1.,places=5)
if __name__=='__main__': unittest.main()
