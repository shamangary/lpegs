"""Score the similarity of two robot-state images."""
import argparse
from pathlib import Path

from head_selection import HEADS
from lpegs.inference import PairScorer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path, help="Two image paths (default: included DROID pair)")
    parser.add_argument("--head", choices=("ensemble", "all", *HEADS), default="ensemble",
                        help="Print the ensemble mean, one head, or every score.")
    parser.add_argument("--device", help="PyTorch device (default: CUDA when available, otherwise CPU)")
    args = parser.parse_args()
    example = Path(__file__).resolve().parent / "example/droid"
    images = args.images or [example / "query.png", example / "gallery/synchronized.png"]
    if len(images) != 2:
        parser.error("Provide two image paths, or omit both to use the included pair.")
    for path in images:
        if not path.is_file():
            parser.error(f"Image file does not exist: {path}")
    scorer = PairScorer(head=args.head, device=args.device)
    for name, score in scorer(*images).items():
        print(f"{name}  {score:.6f}")
