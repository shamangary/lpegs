"""Load the frozen backbone from explicit, local model paths."""

import os
import sys
from pathlib import Path
from collections.abc import Mapping

import torch
from torch.nn import functional as F


class FrozenBackbone:
    def __init__(self, device, source=None, checkpoint=None):
        source = source or os.environ.get("LPEGS_VGGT_SOURCE")
        checkpoint = checkpoint or os.environ.get("LPEGS_VGGT_CHECKPOINT")
        root = Path(__file__).resolve().parents[1]
        checkpoint = checkpoint or root / "backbone/vggt_omega_1b_512.pt"
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Missing VGGT-Ω checkpoint at {checkpoint}. See the README setup instructions.")
        if source:
            if not Path(source).is_dir():
                raise FileNotFoundError(f"Missing VGGT-Ω source directory: {source}")
            sys.path.insert(0, str(Path(source).resolve()))
        from vggt_omega.models.vggt_omega import VGGTOmega

        self.device = torch.device(device)
        self.config = {"precision": "float32"}
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        self.model = VGGTOmega(enable_alignment=False)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(payload, Mapping):
            for key in ("model", "state_dict"):
                if key in payload and isinstance(payload[key], Mapping):
                    payload = payload[key]
                    break
        self.model.load_state_dict(payload, strict=True)
        self.model.eval().to(self.device)
        self.model.requires_grad_(False)
        self.model.aggregator.cached_layer_indices = set(range(24))

    @staticmethod
    def _token_slice(tokens, patch_start, kind):
        return (
            tokens[:, :, patch_start:]
            if kind == "spatial"
            else tokens[:, :, 1:patch_start]
        ).float()

    @staticmethod
    def _prepare(tokens):
        return F.normalize(tokens, p=2, dim=-1)


def distancer(device):
    return FrozenBackbone(device)
