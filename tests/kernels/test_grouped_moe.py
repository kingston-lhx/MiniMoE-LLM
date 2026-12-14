import pytest
import copy
import torch
from minimoe.models.transformer import Config, MoE
from minimoe.peft.lora import inject_lora, LoRALinear
from minimoe.models.transformer import LM

pytestmark = [pytest.mark.cuda, pytest.mark.triton]

def _run_case(mode):
    from minimoe.backends.grouped import enable_grouped_moe
    torch.manual_seed(42)
    c = Config(vocab_size=512, dim=128, hidden=256, heads=4, kv_heads=2, layers=2, context=128, experts=8, top_k=2, moe=True)
    original = LM(c).cuda()
    if mode != 'full':
        inject_lora(original, target=mode, rank=8, alpha=16)
        with torch.no_grad():
            for m in original.modules():
                if isinstance(m, LoRALinear):
                    m.lora_B.normal_(0, 0.01)
    optimized = copy.deepcopy(original)
    assert enable_grouped_moe(optimized) == c.layers
    assert list(original.state_dict()) == list(optimized.state_dict())
    x = torch.randint(0, c.vocab_size, (4, 128), device='cuda')
    y = x.clone()
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[0, 96:] = False
    mask[1, 72:] = False
    y[~mask] = -100
    a = original(x, y, attention_mask=mask)
    b = optimized(x, y, attention_mask=mask)
    logits_error = (a['logits'] - b['logits']).abs().max().item()
    loss_error = abs(a['loss'].item() - b['loss'].item())
    assert torch.allclose(a['logits'], b['logits'], atol=0.0001, rtol=0.0001)
    assert loss_error < 1e-05
    for ca, cb in zip(a['counts'], b['counts']):
        assert torch.allclose(ca, cb)
    a['loss'].backward()
    b['loss'].backward()
    max_grad_error = 0.0
    checked = 0
    for (na, pa), (nb, pb) in zip(original.named_parameters(), optimized.named_parameters()):
        assert na == nb
        if pa.grad is None:
            assert pb.grad is None
            continue
        assert pb.grad is not None
        error = (pa.grad - pb.grad).abs().max().item()
        max_grad_error = max(max_grad_error, error)
        assert torch.allclose(pa.grad, pb.grad, atol=1e-05, rtol=0.001), (na, error)
        checked += 1
    print({'mode': mode, 'logits_max_error': logits_error, 'loss_error': loss_error, 'gradient_max_error': max_grad_error, 'checked_gradients': checked, 'status': 'PASS'})


@pytest.mark.parametrize("mode", ['full', 'attention', 'attention_expert'])
def test_correctness(mode):
    _run_case(mode)
