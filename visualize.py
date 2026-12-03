"""Show the LPEGS token responses for two images or two synchronized frame folders."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.nn import functional as F

from head_selection import HEADS
from lpegs.features import preprocess
from lpegs.inference import PairScorer

# Fixed scales keep the same response the same color in both views and every frame.
RESPONSE_MAX = {"relu": 6, "sigmoid": 1, "additive": 30}
# Sampled inferno anchors, interpolated without a plotting-library dependency.
ANCHORS = np.array(
    [
        [0, 0, 4],
        [31, 12, 72],
        [85, 15, 109],
        [136, 34, 106],
        [186, 54, 85],
        [227, 89, 51],
        [249, 140, 10],
        [249, 201, 50],
        [252, 255, 164],
    ]
)
RAMP = (
    np.stack(
        [np.interp(np.linspace(0, 8, 256), np.arange(9), channel) for channel in ANCHORS.T], axis=1
    )
    .round()
    .astype("uint8")
)
RESAMPLE = getattr(Image, "Resampling", Image)


@torch.inference_mode()
def responses(model, name, tokens):
    """Reduce channels within each block, then average the 24 block responses."""
    total = tokens.new_zeros((tokens.size(0), tokens.size(2)), dtype=torch.float32)
    for layer in tokens.unbind(dim=1):
        x = layer.float()
        raw = model.gate(F.layer_norm(x, (x.size(-1),)))
        if name == "additive":
            value = raw.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-8)
        else:
            gate = raw.relu() if name == "relu" else raw.sigmoid()
            value = gate.mean(-1)
        total += value
    return (total / tokens.size(1)).cpu().numpy()


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


@torch.inference_mode()
def panel(scorer, pair, high_contrast=False):
    pixels, weights, sizes = preprocess(pair)
    height, width = pixels.shape[-2:]
    tokens, mask = scorer.images.extract_preprocessed(pixels, weights)
    # Spatial tokens have image coordinates. The final 16 register tokens do not.
    spatial = tokens[:, :, : mask.shape[-1]]
    cell = 400 if len(scorer.models) == 1 else 320
    tile = (cell - 8, round((cell - 8) * 9 / 16))
    columns = len(scorer.models) + 1
    canvas = Image.new("RGB", (columns * cell, 2 * (tile[1] + 4) + 82), "#151d24")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Camera input", font=font(20), fill="white")
    views = []
    for view, path in enumerate(pair):
        with Image.open(path) as image:
            rgb = ImageOps.contain(image.convert("RGB"), tile, RESAMPLE.LANCZOS)
        x = (cell - rgb.width) // 2
        y = 40 + view * (tile[1] + 4) + (tile[1] - rgb.height) // 2
        views.append((x, y, rgb.size))
        canvas.paste(rgb, (x, y))
        draw.rectangle((x + 4, y + 4, x + 67, y + 26), fill="#151d24")
        draw.text((x + 8, y + 4), ("View A", "View B")[view], font=font(16), fill="white")
    for col, (name, model) in enumerate(scorer.models.items(), start=1):
        left = col * cell
        score = model([(tokens, mask)])[0].sigmoid().item()
        label = "ReLU" if name == "relu" else name.capitalize()
        draw.text((left + 5, 8), label + " response", font=font(20), fill="white")
        draw.text(
            (left + cell - 8, 11),
            f"Pair score {score:.2f}",
            anchor="ra",
            font=font(15),
            fill="white",
        )
        maps = responses(model, name, spatial)
        maximum = RESPONSE_MAX[name]
        for values, (iw, ih), (x, y, size) in zip(maps, sizes, views):
            grid = Image.fromarray(values.reshape(height // 16, width // 16))
            dx, dy = (width - iw) // 2, (height - ih) // 2
            field = (
                grid.resize((width, height), RESAMPLE.BILINEAR)
                .crop((dx, dy, dx + iw, dy + ih))
                .resize(size, RESAMPLE.BILINEAR)
            )
            level = np.clip(np.asarray(field) / maximum, 0, 1)
            if high_contrast:
                level = level * level * (3 - 2 * level)
            canvas.paste(Image.fromarray(RAMP[np.rint(255 * level).astype("uint8")]), (left + x, y))
        y = canvas.height - 25
        ramp = np.linspace(0, 1, cell - 100)
        if high_contrast:
            ramp = ramp * ramp * (3 - 2 * ramp)
        bar = Image.fromarray(RAMP[np.rint(255 * ramp).astype("uint8")][None]).resize(
            (len(ramp), 10)
        )
        canvas.paste(bar, (left + 32, y + 3))
        draw.text((left + 7, y - 2), "0", font=font(15), fill="white")
        draw.text((left + cell - 60, y - 2), f"{maximum:g}", font=font(15), fill="white")

    return canvas


def frame_pairs(a, b):
    suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def filenames(folder):
        return {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes}

    names = filenames(a)
    if not names or names != filenames(b):
        raise ValueError(
            "Both folders must contain images with the same nonempty set of filenames."
        )
    return [(a / name, b / name) for name in sorted(names)]


def write_movie(scorer, pairs, fps, output, high_contrast=False):
    # Publish only a complete encode, including when a later image fails to decode.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / "responses.mp4"
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for pair in pairs:
                panel(scorer, pair, high_contrast).save(encoder.stdin, format="PNG")
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the response video.")
        os.replace(movie, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view_a", type=Path)
    parser.add_argument("view_b", type=Path)
    parser.add_argument("--head", choices=("all", *HEADS), default="all")
    parser.add_argument(
        "--high-contrast",
        action="store_true",
        help="Increase contrast in the spatial response color scale.",
    )
    parser.add_argument("--device", help="Default: CUDA when available, otherwise CPU")
    parser.add_argument("--output", type=Path, help="PNG for two images, MP4 for two frame folders")
    parser.add_argument(
        "--fps", type=float, default=15, help="Frame rate of synchronized input folders"
    )
    args = parser.parse_args()
    pair = (args.view_a, args.view_b)
    movie = all(p.is_dir() for p in pair)
    if not movie and not all(p.is_file() for p in pair):
        parser.error("Provide two image files or two synchronized frame folders.")
    ext = ".mp4" if movie else ".png"
    output = args.output or Path("responses" + ext)
    if output.suffix.lower() != ext:
        parser.error(f"This input requires a {ext} output.")
    if output.resolve() in (p.resolve() for p in pair):
        parser.error("Choose an output path distinct from the input images.")
    if movie and (not np.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be a positive finite number.")
    pairs = frame_pairs(*pair) if movie else [pair]
    scorer = PairScorer(head=args.head, device=args.device)
    if movie:
        write_movie(scorer, pairs, args.fps, output, args.high_contrast)
    else:
        panel(scorer, pair, args.high_contrast).save(output)
    print(output)
