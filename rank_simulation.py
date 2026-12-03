"""Rank the four time offsets from one multi-agent simulation viewpoint."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from head_selection import add_head_argument

ROOT = Path(__file__).resolve().parent
OFFSETS = {"synchronized": 0, "later5": 5, "later10": 10, "later15": 15}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["warehouse", "robot-arms"], default="warehouse")
    parser.add_argument("--lighting", choices=["neutral", "spotlight", "warm", "night"], default="neutral")
    parser.add_argument("--phase", type=int, choices=range(6), default=0)
    parser.add_argument("--camera", default="az2_el1", help="az0_el0 through az11_el3, or az0_el4 (overhead)")
    parser.add_argument("--reference", action="store_true", help="Show the recorded ranking without running inference")
    parser.add_argument("--device", help="PyTorch device for inference")
    add_head_argument(parser)
    args = parser.parse_args()
    if args.reference and args.head != "ensemble":
        parser.error("Recorded scores use the ensemble. Remove --reference to run a single head.")
    archive = ROOT / "example/simulations" / f"{args.scene}-{args.lighting}.zip"
    with ZipFile(archive) as bundle:
        records = json.loads(bundle.read("reference.json"))
        key = f"q{args.phase}/{args.camera}"
        if key not in records:
            parser.error(f"Unknown camera: {args.camera}")
        if args.reference:
            scores = sorted(records[key].items(), key=lambda item: -item[1])
        else:
            import torch
            from rank import rank

            with TemporaryDirectory() as work:
                query = Path(work) / "query.jpg"
                query.write_bytes(bundle.read(f"q{args.phase}_d0_reference.jpg"))
                candidates = []
                for label, offset in OFFSETS.items():
                    path = Path(work) / f"{label}.jpg"
                    path.write_bytes(bundle.read(f"q{args.phase}_d{offset}_{args.camera}.jpg"))
                    candidates.append(path)
                device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
                scores = [(p.stem, s) for p, s in rank(query, candidates, ROOT / "weights", device, args.head)]
        for label, score in scores:
            print(f"{score:.6f}  {label}")


if __name__ == "__main__":
    main()
