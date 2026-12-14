import pytest
import json
import torch

pytestmark = [pytest.mark.cuda, pytest.mark.triton]

def reference(x, weight, counts):
    outputs = []
    start = 0
    for i, count in enumerate(counts):
        end = start + count
        outputs.append(x[start:end] @ weight[i].T)
        start = end
    return torch.cat(outputs, dim=0)

def relative_error(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float()) / torch.linalg.vector_norm(a.float()).clamp_min(1e-12)).item()

def _run_case(counts, k, n, dtype):
    from minimoe.ops.grouped_gemm_backward import grouped_gemm
    torch.manual_seed(42)
    total = sum(counts)
    experts = len(counts)
    x = torch.randn(total, k, device='cuda', dtype=dtype).requires_grad_()
    weight = (torch.randn(experts, n, k, device='cuda', dtype=dtype) / k ** 0.5).requires_grad_()
    offsets = torch.tensor([0] + counts, device='cuda', dtype=torch.int64).cumsum(0)
    ref = reference(x, weight, counts)
    actual = grouped_gemm(x, weight, offsets, max(counts))
    dy = torch.randn_like(ref)
    dx_ref, dw_ref = torch.autograd.grad(ref, (x, weight), grad_outputs=dy)
    dx_actual, dw_actual = torch.autograd.grad(actual, (x, weight), grad_outputs=dy)
    errors = {'forward_error': relative_error(ref, actual), 'input_gradient_error': relative_error(dx_ref, dx_actual), 'weight_gradient_error': relative_error(dw_ref, dw_actual)}
    tolerance = {torch.float32: 1e-05, torch.float16: 0.002, torch.bfloat16: 0.01}[dtype]
    for name, error in errors.items():
        assert error < tolerance, (name, dtype, counts, k, n, error)
    assert torch.isfinite(dx_actual).all()
    assert torch.isfinite(dw_actual).all()
    for i, count in enumerate(counts):
        if count == 0:
            assert torch.count_nonzero(dw_actual[i]).item() == 0
    print(json.dumps({'dtype': str(dtype), 'counts': counts, 'k': k, 'n': n, **errors, 'status': 'PASS'}), flush=True)


@pytest.mark.parametrize("dtype", [
    torch.float32,
    torch.float16,
    torch.bfloat16,
])
@pytest.mark.parametrize("counts", [[1, 0, 0, 1, 0, 0, 0, 0], [33, 17, 65, 9, 0, 3, 31, 7], [128, 128, 128, 128, 128, 128, 128, 128], [1024, 512, 128, 64, 32, 16, 8, 4]])
@pytest.mark.parametrize("k,n", [(512, 1536), (1536, 512), (512, 8), (8, 1536), (512, 16), (16, 1536)])
def test_correctness(counts, k, n, dtype):

    if dtype == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 unavailable")

    _run_case(list(counts), k, n, dtype)
