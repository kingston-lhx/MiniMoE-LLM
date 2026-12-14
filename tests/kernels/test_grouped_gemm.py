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

@torch.inference_mode()
def _run_case(counts, k, n, dtype):
    from minimoe.ops.grouped_gemm import grouped_gemm_forward
    torch.manual_seed(42)
    experts = len(counts)
    total = sum(counts)
    x = torch.randn(total, k, device='cuda', dtype=dtype)
    weight = torch.randn(experts, n, k, device='cuda', dtype=dtype) / k ** 0.5
    offsets = torch.tensor([0] + counts, device='cuda', dtype=torch.int64).cumsum(0)
    expected = reference(x, weight, counts)
    actual = grouped_gemm_forward(x, weight, offsets, max(counts))
    torch.cuda.synchronize()
    diff = (expected.float() - actual.float()).abs()
    max_error = diff.max().item()
    mean_error = diff.mean().item()
    relative_l2 = (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)).item()
    assert torch.isfinite(actual).all()
    tolerance = {torch.float32: 1e-05, torch.float16: 0.002, torch.bfloat16: 0.01}[dtype]
    assert relative_l2 < tolerance, (counts, k, n, dtype, relative_l2)
    print(json.dumps({'dtype': str(dtype), 'counts': counts, 'input_dim': k, 'output_dim': n, 'total_tokens': total, 'max_error': max_error, 'mean_error': mean_error, 'relative_l2': relative_l2, 'status': 'PASS'}), flush=True)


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
