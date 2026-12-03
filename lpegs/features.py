"""Aspect-preserving images and frozen VGGT-Omega tokens."""

from pathlib import Path
import math
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from .backbone import distancer

POLICY = dict(
    train_short_sides=[256, 512],
    train_probabilities=[0.5, 0.5],
    validation_short_side=512,
    test_short_side=512,
    max_long_side=1024,
    patch_multiple=16,
    resize="bicubic, preserve ratio, cap long side, round pixels",
    augmentation="Online; same scale for QP/QN within each triplet; no new source files",
    padding="centered neutral RGB 0.5 to common pair canvas",
    pooling="fractional valid-pixel patch weights; score differences use intersection",
    attention="Padding is visible to frozen backbone attention; pooling masks exclude it",
)


def dimensions(width, height, dataset=None, short_side=512):
    factor = min(short_side / min(width, height), 1024 / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def preprocess(paths, dataset=None, short_side=512):
    arrays = []
    sizes = []
    for path in paths:
        with Image.open(path) as im:
            size = dimensions(*im.size, dataset, short_side)
            arrays.append(
                np.array(
                    im.convert("RGB").resize(size, getattr(Image, "Resampling", Image).BICUBIC),
                    dtype=np.float32,
                )
                / 255.0
            )
            sizes.append(size)
    width = math.ceil(max(w for w, h in sizes) / 16) * 16
    height = math.ceil(max(h for w, h in sizes) / 16) * 16
    batch = torch.full((len(paths), 3, height, width), 0.5)
    valid = torch.zeros((len(paths), 1, height, width))
    for i, (a, (w, h)) in enumerate(zip(arrays, sizes)):
        left = (width - w) // 2
        top = (height - h) // 2
        batch[i, :, top : top + h, left : left + w] = torch.from_numpy(a).permute(
            2, 0, 1
        )
        valid[i, :, top : top + h, left : left + w] = 1
    weights = F.avg_pool2d(valid, 16, 16).flatten(1)
    return batch, weights, sizes


class AspectImages:
    policy = POLICY
    independent = False
    gpu_resident = False
    backbone_description = "frozen VGGT-Omega paired forward; pair-conditioned embeddings; aspect preserved"

    def __init__(self, device):
        self.d = distancer(device)
        assert self.d.model.aggregator.patch_size == 16
        assert self.d.model.aggregator.patch_token_start - 1 == 16

    def get(self, pair, dataset=None):
        short_side = 512
        if len(pair) == 3:
            pair, short_side = pair[:2], int(pair[2])
        assert short_side in (256, 512)
        if self.independent:
            return [self.extract([p], dataset, short_side) for p in pair]
        return [self.extract(pair, dataset, short_side)]

    def extract(self, paths, dataset=None, short_side=512):
        pixels, weights, _ = preprocess(paths, dataset, short_side)
        return self.extract_preprocessed(pixels, weights)

    def extract_preprocessed(self, pixels, weights):
        with torch.no_grad():
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=self.d.config["precision"] == "bf16",
            ):
                fs, start = self.d.model.aggregator(pixels.to(self.d.device)[None])
            layers = []
            for layer in range(24):
                s = self.d._prepare(
                    self.d._token_slice(fs[layer], int(start), "spatial")
                )[0]
                r = self.d._prepare(
                    self.d._token_slice(fs[layer], int(start), "register")
                )[0]
                layers.append(torch.cat((s, r), 1))
            tokens = torch.stack(layers, 1).half()
            if self.gpu_resident:
                weights = weights.to(tokens.device)
            else:
                tokens = tokens.cpu()
        assert tokens.shape[-2] == weights.shape[-1] + 16
        return tokens, weights


class TokenBatch(list):
    @property
    def shape(self):
        return (len(self), 2, 24, 0, 2048)


class AspectFeatures:
    gpu_resident_training = False

    def __init__(self, device, plan):
        self.images = AspectImages(device)
        self.records = plan["records"]

    def get(self, ids, reverse=None):
        result = TokenBatch()
        # Optional training residency avoids repeated host/device copies across
        # heads. Extraction remains serial with identical FP16 rounding.
        self.images.gpu_resident = reverse is None or self.gpu_resident_training
        short_side = (
            (256 if torch.rand(()).item() < 0.5 else 512)
            if reverse is not None
            else 512
        )
        for i, flip in zip(ids, reverse if reverse is not None else [False] * len(ids)):
            r = self.records[i]
            pair = r["pair"][::-1] if flip else r["pair"]
            result.append(self.images.get((*pair, short_side), r["dataset"])[0])
        return result
