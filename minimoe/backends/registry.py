"""Unified configuration and activation of MoE backends."""

from dataclasses import dataclass

SUPPORTED_BACKENDS = (
    "loop",
    "batched",
    "grouped",
)


@dataclass(frozen=True)
class BackendReport:

    backend: str
    router_fp32: bool
    backend_layers: int
    router_layers: int


def validate_backend_config(
    backend,
    dropout,
    deterministic,
    precision,
    router_fp32,
):

    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported MoE backend: {backend}"
        )

    if backend != "loop" and dropout != 0.0:
        raise ValueError(
            "Optimized MoE backends require --dropout 0"
        )

    if backend != "loop" and deterministic:
        raise ValueError(
            "Deterministic execution is not validated "
            "for optimized MoE backends"
        )

    if backend == "grouped" and precision != "bf16":
        raise ValueError(
            "Formal grouped training is currently "
            "restricted to BF16"
        )

    if backend == "grouped" and not router_fp32:
        raise ValueError(
            "Grouped training requires --router_fp32 "
            "for the validated configuration"
        )


def configure_backend(
    model,
    backend="loop",
    router_fp32=False,
):

    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported MoE backend: {backend}"
        )

    c = model.c

    if not c.moe and (
        backend != "loop" or router_fp32
    ):
        raise ValueError(
            "Selected backend requires an MoE model"
        )

    backend_layers = 0
    router_layers = 0

    if backend == "batched":

        from minimoe.backends.batched import (
            enable_batched_moe
        )

        backend_layers = enable_batched_moe(model)

    elif backend == "grouped":

        from minimoe.backends.grouped import (
            enable_grouped_moe
        )

        backend_layers = enable_grouped_moe(model)

    if backend != "loop":
        if backend_layers != c.layers:
            raise RuntimeError(
                f"Backend injection mismatch: "
                f"{backend_layers}/{c.layers}"
            )

    if router_fp32:

        from minimoe.backends.router_fp32 import (
            enable_fp32_router
        )

        router_layers = enable_fp32_router(model)

        if router_layers != c.layers:
            raise RuntimeError(
                f"Router injection mismatch: "
                f"{router_layers}/{c.layers}"
            )

    return BackendReport(
        backend=backend,
        router_fp32=router_fp32,
        backend_layers=backend_layers,
        router_layers=router_layers,
    )
