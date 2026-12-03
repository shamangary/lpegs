"""Capacity-comparable controls for token-local adaptation, without extra supervision."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .model import AspectScore
from .head import ScoreHead
from .difference import normalize_squared_differences

VARIANTS = (
    "relu_local",
    "additive_local",
    "relu_shared",
    "bounded2_local",
    "ungated_wide",
)


class MechanismScore(AspectScore):
    def __init__(
        self,
        head,
        variant,
        difference_normalization="none",
        difference_normalization_eps=1e-12,
    ):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(
            head,
            "none" if variant == "ungated_wide" else "relu",
            8,
            difference_normalization=difference_normalization,
            difference_normalization_eps=difference_normalization_eps,
        )
        if self.difference_normalization != "none" and variant != "additive_local":
            raise ValueError(
                f"Squared-difference normalization is not supported for mechanism variant {variant}"
            )
        self.variant = variant
        if variant == "ungated_wide":
            design = dict(head.design, width=16)
            self.head = ScoreHead(width=16).to(head.bias.device)
        elif variant in ("additive_local", "bounded2_local"):
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def transform(self, x, weights):
        if self.variant == "ungated_wide":
            return x
        if self.variant == "relu_shared":
            pooled = (x * weights[:, None, :, None]).sum(2, keepdim=True) / weights.sum(
                1
            )[:, None, None, None].clamp_min(1)
            g = F.relu(self.gate(F.layer_norm(pooled, (2048,))))
            return x * g
        h = self.gate(F.layer_norm(x, (2048,)))
        if self.variant == "additive_local":
            return x + h
        if self.variant == "bounded2_local":
            return x * (2 * torch.sigmoid(h))
        return x * F.relu(h)

    def forward(self, batch, nsp=None):
        values = []
        for tokens, mask in batch:
            x = tokens.to(self.head.mean.device, dtype=torch.float32)
            mask = mask.to(x.device)
            energies = []
            for family, (lo, hi) in enumerate(
                [(0, x.shape[-2] - 16), (x.shape[-2] - 16, x.shape[-2])]
            ):
                weights = mask if family == 0 else x.new_ones(2, 16)
                piece = x[:, :, lo:hi]
                if self.training and self.variant != "ungated_wide":
                    y = checkpoint(self.transform, piece, weights, use_reentrant=False)
                else:
                    y = self.transform(piece, weights)
                common = torch.minimum(weights[0], weights[1])[None, :, None]
                diff = normalize_squared_differences(
                    (y[0] - y[1]).square(),
                    self.difference_normalization,
                    self.difference_normalization_eps,
                    getattr(self, "difference_clip_mean_factor", None),
                    getattr(self, "difference_clip_absolute", None),
                )
                energies.append(
                    (diff * common).sum(1)
                    / common.sum(1).clamp_min(1)
                )
            e = torch.cat(energies, 0)[None]
            z = ((e.double() - self.head.mean) / self.head.scale).flatten(1)
            values.append(self.head.standardized_logits(z))
        return torch.cat(values), None

    @torch.no_grad()
    def diagnostic_statistics(self, bundle):
        """Describe modulation and readout scale without changing RNG or gradients.

        Token-local moments use up to 64 evenly spaced spatial tokens per view;
        shared gates still pool all valid tokens, as in the training forward.
        These are training diagnostics, not localization or causal evidence.
        """
        tokens, mask = bundle
        x = tokens.to(self.head.mean.device, dtype=torch.float32)
        mask = mask.to(x.device)
        result = {
            "readout_norms": {
                name: float(p.norm()) for name, p in self.head.named_parameters()
            },
            "families": {},
        }
        for family, (lo, hi) in zip(
            ("spatial", "register"),
            [(0, x.shape[-2] - 16), (x.shape[-2] - 16, x.shape[-2])],
        ):
            piece = x[:, :, lo:hi]
            weights = mask if family == "spatial" else x.new_ones(2, 16)
            ids = torch.linspace(
                0, piece.shape[2] - 1, min(64, piece.shape[2]), device=x.device
            ).long()
            sample = piece[:, :, ids]
            valid = weights[:, ids] > 0
            if self.variant == "ungated_wide":
                y = sample
                g = torch.ones_like(sample)
            elif self.variant == "relu_shared":
                pooled = (piece * weights[:, None, :, None]).sum(
                    2, keepdim=True
                ) / weights.sum(1)[:, None, None, None].clamp_min(1)
                g = F.relu(self.gate(F.layer_norm(pooled, (2048,)))).expand_as(sample)
                y = sample * g
            else:
                h = self.gate(F.layer_norm(sample, (2048,)))
                if self.variant == "additive_local":
                    y = sample + h
                    g = None
                else:
                    g = (
                        2 * torch.sigmoid(h)
                        if self.variant == "bounded2_local"
                        else F.relu(h)
                    )
                    y = sample * g
            a = sample.permute(0, 2, 1, 3)[valid]
            b = y.permute(0, 2, 1, 3)[valid]
            stats = {
                "sampled_valid_tokens": int(valid.sum()),
                "input_rms": float(a.square().mean().sqrt()),
                "output_rms": float(b.square().mean().sqrt()),
                "relative_update_norm": float(
                    (b - a).norm() / a.norm().clamp_min(1e-12)
                ),
            }
            if g is not None:
                v = g.permute(0, 2, 1, 3)[valid]
                stats.update(
                    gate_mean=float(v.mean()),
                    gate_rms=float(v.square().mean().sqrt()),
                    below_one_fraction=float((v < 1).float().mean()),
                    above_one_fraction=float((v > 1).float().mean()),
                    zero_fraction=float((v == 0).float().mean()),
                )
            result["families"][family] = stats
        return result
