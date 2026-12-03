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

COLORS = np.array([[0, 0, 0], [36, 86, 207], [241, 138, 44], [229, 43, 50], [146, 0, 20]])
ALPHA = np.array([0.54, 0.42, 0.30, 0.48, 0.60])
HIGH_CONTRAST_COLORS = np.array(
    [[8, 3, 22], [83, 18, 130], [194, 52, 94], [255, 143, 34], [255, 248, 132]]
)
THRESHOLDS = {"relu": (0.5, 1, 1.5, 3), "sigmoid": (0.2, 0.4, 0.6, 0.8), "additive": (1, 3, 10, 30)}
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
    colors = HIGH_CONTRAST_COLORS if high_contrast else COLORS
    pixels, weights, sizes = preprocess(pair)
    height, width = pixels.shape[-2:]
    tokens, mask = scorer.images.extract_preprocessed(pixels, weights)
    columns = len(scorer.models) + 1
    tile = (272, 164)
    canvas = Image.new("RGB", (columns * 280, 536), "#152329")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Camera input", font=font(19), fill="white")
    views = []
    boxes = []
    for view, (iw, ih) in enumerate(sizes):
        left, top = (width - iw) // 2, (height - ih) // 2
        boxes.append((left, top, left + iw, top + ih))
        with Image.open(pair[view]) as image:
            views.append(ImageOps.contain(image.convert("RGB"), tile, RESAMPLE.LANCZOS))
        rgb = views[-1]
        canvas.paste(
            rgb, (4 + (tile[0] - rgb.width) // 2, 45 + view * 170 + (tile[1] - rgb.height) // 2)
        )
        y = 45 + view * 170 + (tile[1] - rgb.height) // 2
        draw.rectangle((6, y + 2, 65, y + 24), fill="#152329")
        draw.text((10, y + 3), ("View A", "View B")[view], font=font(15), fill="white")
    draw.text((8, 394), "Register slots (4 x 4)", font=font(17), fill="white")
    draw.text((8, 425), "View A  /  View B", font=font(16), fill="white")
    for col, (name, model) in enumerate(scorer.models.items(), start=1):
        x = col * 280 + 4
        score = model([(tokens, mask)])[0].sigmoid().item()
        label = "ReLU" if name == "relu" else name.capitalize()
        draw.text((x, 8), f"{label}   {score:.3f}", font=font(19), fill="white")
        maps = responses(model, name, tokens)
        limits = THRESHOLDS[name]
        for view, rgb in enumerate(views):
            patches = maps[view, :-16].reshape(height // 16, width // 16)
            grid = Image.fromarray(patches).resize((width, height), RESAMPLE.NEAREST)
            grid = grid.crop(boxes[view]).resize(rgb.size, RESAMPLE.NEAREST)
            bins = np.digitize(grid, limits)
            alpha = 0.88 if high_contrast else ALPHA[bins, None]
            overlay = Image.fromarray(
                np.uint8(np.asarray(rgb) * (1 - alpha) + colors[bins] * alpha)
            )
            canvas.paste(
                overlay,
                (x + (tile[0] - rgb.width) // 2, 45 + view * 170 + (tile[1] - rgb.height) // 2),
            )
            slots = np.digitize(maps[view, -16:].reshape(4, 4), limits)
            reg = Image.fromarray(colors[slots].astype("uint8")).resize((84, 84), RESAMPLE.NEAREST)
            canvas.paste(reg, (x + 20 + view * 138, 391))
        for i, label in enumerate([f"<{limits[0]:g}", *(f"{v:g}+" for v in limits)]):
            dx = x + 53 * i
            draw.rectangle((dx, 494, dx + 15, 508), fill=tuple(colors[i]))
            draw.text((dx + 18, 492), label, font=font(13), fill="white")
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
        help="Use stronger response colors with brighter high values and more opaque overlays.",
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
