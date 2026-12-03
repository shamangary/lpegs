"""Independent COCO detector proposals for stationary-ego CARLA auditing.

These are unlabelled candidates, not accepted geometry ground truth.
"""

import json
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path.cwd()
OUT = ROOT / "splits/v2/carla_actor_proposals"


def main():
    OUT.mkdir(exist_ok=True)
    torch.hub.set_dir(str(ROOT / "data/audit_model_weights"))
    torch.set_num_threads(4)
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights).eval().cuda()
    segments = json.loads(
        (ROOT / "splits/v2/carla_stationary_segments.json").read_text()
    )["reports"]
    jobs = []
    for report in segments:
        town = report["town"]
        condition = "ClearSunset" if town == "Town10" else "ClearNoon"
        for si, segment in enumerate(report["stationary_segments"]):
            times = segment["frames"]
            if len(times) < 10:
                continue
            for j in range(len(times)):
                t = times[j]
                path = (
                    ROOT
                    / f"raw/laia/extracted/data-net/ted/users/D037/{town}/R01/RGB/Central/{condition}/D037_{town}_R01_RGB_Central_{condition}_{t:07d}.jpg"
                )
                if path.exists():
                    jobs.append((town, condition, si, t, path))
    start = time.time()
    for i, (town, condition, segment, frame, path) in enumerate(jobs):
        dest = OUT / f"{town}_{frame}.json"
        if not dest.exists():
            with Image.open(path) as image:
                image = image.convert("RGB")
                size = image.size
                x = pil_to_tensor(image).float().div_(255).cuda()
            with torch.inference_mode():
                prediction = model([x])[0]
            keep = (prediction["scores"] >= 0.8) & torch.isin(
                prediction["labels"], torch.tensor([1, 2, 3, 4, 6, 8], device="cuda")
            )
            result = {
                "town": town,
                "condition": condition,
                "segment": segment,
                "frame": frame,
                "image": str(path),
                "image_size": list(size),
                "detector": "torchvision FasterRCNN ResNet50 FPN COCO default",
                "weights_url": weights.url,
                "status": "unlabelled_detection_proposal",
                "boxes": prediction["boxes"][keep].cpu().tolist(),
                "labels": prediction["labels"][keep].cpu().tolist(),
                "scores": prediction["scores"][keep].cpu().tolist(),
            }
            dest.write_text(json.dumps(result, indent=2) + "\n")
        if i % 25 == 0 or i == len(jobs) - 1:
            status = {
                "processed": i + 1,
                "total": len(jobs),
                "seconds": time.time() - start,
                "complete": i == len(jobs) - 1,
                "negative_labels_approved": 0,
            }
            (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            print(status, flush=True)


if __name__ == "__main__":
    main()
