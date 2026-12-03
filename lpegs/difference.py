"""Optional normalization of each token's squared channel differences."""

import math

import torch
from torch.nn import functional as F


def validate_difference_normalization(normalization="none", eps=1e-12):
    normalization = "none" if normalization is None else normalization
    if normalization not in ("none", "l2_channels"):
        raise ValueError(f"Unsupported squared-difference normalization: {normalization}")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Squared-difference normalization epsilon must be finite and positive")
    return normalization


def normalize_squared_differences(values, normalization="none", eps=1e-12, clip_mean_factor=None, clip_absolute=None):
    """Normalize across channels before any token averaging; preserve zeros."""
    normalization = validate_difference_normalization(normalization, eps)
    if clip_absolute is not None:
        if clip_mean_factor is not None:
            raise ValueError("Choose mean-relative or absolute clipping, not both")
        if not math.isfinite(clip_absolute) or clip_absolute <= 0:
            raise ValueError("Absolute difference cap must be finite and positive")
        values = values.clamp_max(clip_absolute)
    if clip_mean_factor is not None:
        if not math.isfinite(clip_mean_factor) or clip_mean_factor <= 0:
            raise ValueError("Difference clipping factor must be finite and positive")
        # Independent threshold for every pair, layer and token, before pooling.
        values = torch.minimum(values, clip_mean_factor * values.mean(dim=-1, keepdim=True))
    if normalization == "none":
        return values
    return F.normalize(values, p=2, dim=-1, eps=eps)
