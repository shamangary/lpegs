"""Cross-view similarity for a single image pair."""
from pathlib import Path

import torch

from head_selection import HEADS
from .features import AspectImages
from .model import load_model


class PairScorer:
    def __init__(self, head="ensemble", weights=None, device=None):
        if head not in ("all", "ensemble", *HEADS):
            raise ValueError(f"Unknown head: {head}")
        self.head = head
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = Path(weights) if weights is not None else Path(__file__).resolve().parents[1] / "weights"
        self.images = AspectImages(device)
        self.images.gpu_resident = True
        names = HEADS if head in ("ensemble", "all") else (head,)
        self.models = {name: load_model(weights / f"{name}.pt", device) for name in names}

    @torch.inference_mode()
    def __call__(self, image_a, image_b):
        """Return named similarity scores, each between zero and one."""
        features = self.images.get([image_a, image_b])
        scores = {name: model(features)[0].sigmoid().item() for name, model in self.models.items()}
        if self.head in ("ensemble", "all"):
            mean = sum(scores.values()) / len(scores)
            if self.head == "ensemble":
                return {"ensemble": mean}
            scores["ensemble"] = mean
        return scores
