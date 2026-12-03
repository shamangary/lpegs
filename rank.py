"""Rank candidate images by cross-view state similarity."""
import argparse
from pathlib import Path

import torch

from head_selection import HEADS, add_head_argument
from lpegs.features import AspectImages
from lpegs.model import load_model

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def rank(query, candidates, weights, device, head="ensemble"):
    if head not in ("ensemble", *HEADS):
        raise ValueError(f"Unknown head: {head}")
    names = HEADS if head == "ensemble" else (head,)
    images = AspectImages(device)
    images.gpu_resident = True
    models = [load_model(weights / f"{name}.pt", device)
              for name in names]
    scores = []
    for candidate in candidates:
        features = images.get([query, candidate])
        probabilities = [model(features)[0].sigmoid().item() for model in models]
        scores.append((candidate, sum(probabilities) / len(models)))
    return sorted(scores, key=lambda row: -row[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=["warehouse", "droid", "rh20t"], default="warehouse")
    parser.add_argument("--query", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_head_argument(parser)
    args = parser.parse_args()
    example = ROOT / "example"
    if args.example != "warehouse":
        example = example / args.example
    query = args.query or example / ("query.png" if args.example == "droid" else "query.jpg")
    gallery = args.gallery or example / "gallery"
    candidates = sorted(p for p in gallery.iterdir()
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not candidates:
        parser.error("Gallery must contain JPEG or PNG images")
    for candidate, score in rank(query, candidates, args.weights, args.device, args.head):
        print(f"{score:.6f}  {candidate.name}")
