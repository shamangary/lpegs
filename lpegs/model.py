"""Token-local adaptation and padding-aware paired scoring."""

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .head import ScoreHead, fresh_head
from .difference import normalize_squared_differences, validate_difference_normalization


class BottleneckTokenGate(nn.Module):
    def __init__(self, head, activation="relu", width=8):
        super().__init__()
        self.head = copy.deepcopy(head)
        self.activation = activation
        self.width = width
        if activation != "none":
            self.gate = nn.Sequential(
                nn.Linear(2048, width), nn.ReLU(), nn.Linear(width, 2048)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(
                self.gate[-1].bias, 1.0 if activation == "relu" else math.log(99)
            )

    def modulate(self, x):
        if self.activation == "none":
            return x, x.new_ones((*x.shape[:-2], x.shape[-1]))
        h = self.gate(F.layer_norm(x, (2048,)))
        if self.activation == "relu":
            g = F.relu(h)
        elif self.activation == "softplus":
            g = F.softplus(h)
        else:
            g = torch.sigmoid(h)
        return g * x, g.mean(-2)


class AspectScore(BottleneckTokenGate):
    def __init__(
        self,
        head,
        activation="relu",
        width=8,
        difference_normalization="none",
        difference_normalization_eps=1e-12,
    ):
        super().__init__(head, activation, width)
        self.difference_normalization = validate_difference_normalization(
            difference_normalization, difference_normalization_eps
        )
        self.difference_normalization_eps = difference_normalization_eps

    def forward(self, batch, nsp=None):
        results = []
        means = []
        for tokens, mask in batch:
            x = tokens[None].to(self.head.mean.device, dtype=torch.float32)
            mask = mask.to(x.device)
            common = torch.minimum(mask[0], mask[1])[None, None, :, None]
            energies = []
            gates = []
            for j, (lo, hi) in enumerate(
                [(0, x.shape[-2] - 16), (x.shape[-2] - 16, x.shape[-2])]
            ):
                piece = x[:, :, :, lo:hi]
                if self.training and self.activation != "none":
                    y, g = checkpoint(self.modulate, piece, use_reentrant=False)
                else:
                    y, g = self.modulate(piece)
                diff = normalize_squared_differences(
                    (y[:, 0] - y[:, 1]).square(),
                    self.difference_normalization,
                    self.difference_normalization_eps,
                    getattr(self, "difference_clip_mean_factor", None),
                    getattr(self, "difference_clip_absolute", None),
                )
                e = (
                    (diff * common).sum(-2) / common.sum(-2).clamp_min(1)
                    if j == 0
                    else diff.mean(-2)
                )
                energies.append(e)
                gates.append(g)
            e = torch.cat(energies, 1)
            standardized = ((e.double() - self.head.mean) / self.head.scale).flatten(1)
            results.append(self.head.standardized_logits(standardized))
            means.append(torch.cat(gates, 2))
        return torch.cat(results), torch.cat(means)


def load_model(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    difference_normalization = validate_difference_normalization(
        payload.get("difference_normalization", "none"),
        payload.get("difference_normalization_eps", 1e-12),
    )
    if payload.get('control_name'):
        from .ensemble_controls import make_control
        model = make_control(payload['control_name'], payload.get('initialization_seed', 20261007))
        model.load_state_dict(state, strict=True)
        if model.head.mean.count_nonzero() or not torch.all(model.head.scale == 1):
            raise ValueError('This model requires neutral readout buffers')
        return model.to(device).eval()
    variant = payload.get("variant")
    if payload.get("controlled_experiment", {}).get("architecture") == "local_additive_standard_scalar_readout":
        variant = "additive_local"
    if variant is not None:
        from .controls import MechanismScore

        model = MechanismScore(
            fresh_head(),
            variant,
            difference_normalization=difference_normalization,
            difference_normalization_eps=payload.get("difference_normalization_eps", 1e-12),
        )
    else:
        model = AspectScore(
            fresh_head(),
            payload.get("activation", "relu"),
            payload.get("gate_width", 8),
            difference_normalization=difference_normalization,
            difference_normalization_eps=payload.get("difference_normalization_eps", 1e-12),
        )
    model.load_state_dict(state, strict=True)
    if model.head.mean.count_nonzero() or not torch.all(model.head.scale == 1):
        raise ValueError("This model requires neutral readout buffers")
    return model.to(device).eval()
