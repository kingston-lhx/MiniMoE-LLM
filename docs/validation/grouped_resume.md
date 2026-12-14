# Grouped GEMM Resume Validation

## Experimental Setup

- GPU: NVIDIA RTX 4090 D
- Precision: BF16
- Router: FP32
- Backend: Triton Grouped GEMM
- LoRA: Attention + Expert, rank 8
- Seed: 42
- Control A: continuous 20 steps
- Control B: independent continuous 20 steps
- Resume: 10 steps + checkpoint recovery + 10 steps

## Results

| Metric | A-B | A-Resume | B-Resume |
|---|---:|---:|---:|
| Maximum CE difference | 7.69567e-4 | 6.05080e-4 | 6.42061e-4 |
| Maximum gradient norm difference | 1.24353e-3 | 1.06055e-3 | 4.47720e-4 |
| Maximum parameter error | 5.83246e-5 | 8.78461e-5 | 6.81691e-5 |
| Global relative L2 | 1.64484e-4 | 1.62596e-4 | 1.66032e-4 |
| LoRA A relative L2 | 8.62440e-5 | 8.83632e-5 | 9.07646e-5 |
| LoRA B relative L2 | 1.25692e-2 | 1.22487e-2 | 1.24755e-2 |

## Conclusion

Numerical differences occur before the checkpoint recovery
boundary. Resume discrepancies are comparable to the observed
run-to-run variation of independent continuous training.

Checkpoint recovery is operational. Bitwise reproducibility
is not guaranteed by the non-deterministic Grouped GEMM backend.

The original deterministic resume test remains unchanged
in its numerical acceptance criteria.

## Limitations

The comparison uses one additional control run, one GPU,
one seed, and 20 optimizer steps. It does not establish
statistical equivalence or isolate individual CUDA operators.
