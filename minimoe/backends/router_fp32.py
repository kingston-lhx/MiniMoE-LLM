from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimoe.models.transformer import MoE


def fp32_router_forward(self, x):

    with torch.autocast(
        device_type=x.device.type,
        enabled=False
    ):

        return F.linear(
            x.float(),
            self.weight.float(),
            None if self.bias is None
            else self.bias.float()
        )


def enable_fp32_router(model):

    count = 0

    for module in model.modules():

        if isinstance(module, MoE):

            assert isinstance(
                module.router,
                nn.Linear
            )

            module.router.forward = MethodType(
                fp32_router_forward,
                module.router
            )

            count += 1

    return count
