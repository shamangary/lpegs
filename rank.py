"""Rank candidate images by cross-view state similarity."""
import argparse
from pathlib import Path

import torch

from lpegs.features import AspectImages
from lpegs.model import load_model

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def rank(query, candidates, weights, device):
    images = AspectImages(device)
    images.gpu_resident = True
    models = [load_model(weights / f"{name}.pt", device)
              for name in ("sigmoid", "additive", "relu")]
    scores = []
    for candidate in candidates:
        features = images.get([query, candidate])
        probabilities = [model(features)[0].sigmoid().item() for model in models]
        scores.append((candidate, sum(probabilities) / len(models)))
    return sorted(scores, key=lambda row: -row[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, default=ROOT / "example/query.jpg")
    parser.add_argument("--gallery", type=Path, default=ROOT / "example/gallery")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    candidates = sorted(p for p in args.gallery.iterdir()
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not candidates:
        parser.error("Gallery must contain JPEG or PNG images")
    for candidate, score in rank(args.query, candidates, args.weights, args.device):
        print(f"{score:.6f}  {candidate.name}")
