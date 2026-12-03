"""The current separate spatial/register MLP readout, checkpoint compatible."""

import copy
import torch
from torch import nn
from torch.nn import functional as F


class ScoreHead(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.blocks, self.channels, self.families = 24, 2048, 2
        self.ids = [0, 1]
        self.width = width
        self.design = dict(
            name="joint_mlp_separate",
            input="joint",
            kind="mlp",
            shared_family=False,
            blocks=24,
            channels=2048,
            width=width,
            rank=1,
        )
        self.metadata = {}
        self.register_buffer("mean", torch.zeros(48, 2048, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(48, 2048, dtype=torch.float64))
        self.projection = nn.Parameter(torch.randn(2, 2048, width) * (2 / 2048) ** 0.5)
        self.projection_bias = nn.Parameter(torch.zeros(2, width))
        self.aggregate = nn.Parameter(torch.zeros(2, 24, width))
        self.bias = nn.Parameter(torch.ones(()))

    def standardized_logits(self, values):
        shape = values.shape[:-1]
        x = values.reshape(-1, 2, 24, 2048).float()
        h = torch.relu(
            torch.einsum("bflc,fcr->bflr", x, self.projection.expand(2, -1, -1))
            + self.projection_bias[:, None, :]
        )
        return ((h * self.aggregate).sum((1, 2, 3)) + self.bias).reshape(shape)

    def penalty(self, register_penalty=10.0):
        pnorm = self.projection.square().sum(1)
        multipliers = self.mean.new_tensor([1.0, register_penalty]).float()
        return (pnorm * self.aggregate.square().sum(1) * multipliers[:, None]).sum()


def fresh_head(device="cpu"):
    return ScoreHead().to(device)
