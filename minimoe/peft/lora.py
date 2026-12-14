import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):

    def __init__(
        self,
        base,
        rank=8,
        alpha=16,
        dropout=0.0
    ):
        super().__init__()

        if not isinstance(base, nn.Linear):
            raise TypeError("Expected nn.Linear")

        if not 0 < rank <= min(
            base.in_features,
            base.out_features
        ):
            raise ValueError("Invalid LoRA rank")

        if alpha <= 0:
            raise ValueError("Invalid LoRA alpha")

        self.base = base

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.in_features = base.in_features
        self.out_features = base.out_features

        self.dropout = nn.Dropout(dropout)

        self.merged = False

        for p in self.base.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Parameter(
            base.weight.new_empty(
                rank,
                base.in_features
            )
        )

        self.lora_B = nn.Parameter(
            base.weight.new_zeros(
                base.out_features,
                rank
            )
        )

        nn.init.kaiming_uniform_(
            self.lora_A,
            a=math.sqrt(5)
        )

    def forward(self, x):

        result = self.base(x)

        if self.merged:
            return result

        delta = F.linear(
            self.dropout(x),
            self.lora_A
        )

        delta = F.linear(
            delta,
            self.lora_B
        )

        return result + delta * self.scaling

    def delta_weight(self):

        return (
            self.lora_B.float()
            @ self.lora_A.float()
        ) * self.scaling

    @torch.no_grad()
    def merge(self):

        if self.training:
            raise RuntimeError(
                "Switch to eval mode before merging"
            )

        if not self.merged:

            self.base.weight.add_(
                self.delta_weight().to(
                    self.base.weight.dtype
                )
            )

            self.merged = True

    @torch.no_grad()
    def unmerge(self):

        if self.merged:

            self.base.weight.sub_(
                self.delta_weight().to(
                    self.base.weight.dtype
                )
            )

            self.merged = False

    def train(self, mode=True):

        if mode and self.merged:
            self.unmerge()

        return super().train(mode)


ATTENTION_PATTERN = re.compile(
    r"blocks\.\d+\.attn\.(q|k|v|o)"
)

EXPERT_PATTERN = re.compile(
    r"blocks\.\d+\.ff\.experts\.\d+\.(g|u|o)"
)

ROUTER_PATTERN = re.compile(
    r"blocks\.\d+\.ff\.router"
)


def inject_lora(
    model,
    target="attention",
    rank=8,
    alpha=16,
    dropout=0.0,
    train_router=False
):

    if target not in [
        "attention",
        "expert",
        "attention_expert"
    ]:
        raise ValueError(target)

    if any(
        isinstance(m, LoRALinear)
        for m in model.modules()
    ):
        raise RuntimeError("LoRA already injected")

    selected = []

    for name, module in model.named_modules():

        if not isinstance(module, nn.Linear):
            continue

        is_attention = bool(
            ATTENTION_PATTERN.fullmatch(name)
        )

        is_expert = bool(
            EXPERT_PATTERN.fullmatch(name)
        )

        use = (
            target in ["attention", "attention_expert"]
            and is_attention
        ) or (
            target in ["expert", "attention_expert"]
            and is_expert
        )

        if use:
            selected.append((name, module))

    if not selected:
        raise RuntimeError("No target modules found")

    # Freeze all pretrained parameters.

    for p in model.parameters():
        p.requires_grad_(False)

    names = []

    for name, module in selected:

        parent_name, child_name = name.rsplit(".", 1)

        parent = model.get_submodule(parent_name)

        adapter = LoRALinear(
            module,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )

        setattr(parent, child_name, adapter)

        names.append(name)

    if train_router:

        for name, module in model.named_modules():

            if ROUTER_PATTERN.fullmatch(name):

                for p in module.parameters():
                    p.requires_grad_(True)

    return names


def parameter_statistics(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total-trainable,
        "trainable_ratio": trainable/total
    }


def merge_lora(model):

    model.eval()

    for module in model.modules():

        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora(model):

    for module in model.modules():

        if isinstance(module, LoRALinear):
            module.unmerge()


def merge_and_unload(model):

    merge_lora(model)

    modules = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]

    for name, module in modules:

        parent_name, child_name = name.rsplit(".", 1)

        parent = model.get_submodule(parent_name)

        setattr(parent, child_name, module.base)

    return model
