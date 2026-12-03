"""Reproduce the CPU ISP and PNG encoding used for the LPEGS paper frames."""

import cv2
import numpy as np

from .vendor.isp_on_raw_img import isp_pipeline


def render(sources, alpha):
    arrays = [np.load(path, allow_pickle=False) for path in sources]
    if any(a.dtype != np.uint16 or a.ndim != 2 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError(f"Expected matching uint16 Bayer planes: {sources}")
    raw = arrays[0]
    if alpha is not None:
        mixed = alpha * raw.astype(np.float32) + (1 - alpha) * arrays[1].astype(np.float32)
        raw = np.clip(np.rint(mixed), 0, 65535).astype(np.uint16)

    # Pinned upstream isp_config.yaml, using the CPU branch of batch_isp.
    bgr, _ = isp_pipeline(
        raw, pattern="GBRG", center_radius_ratio=0.12, lsc_strength=1.28,
        sigma_ratio=0.25, gain_clip=4.0, raw_denoise=True,
        bilateral_sigma_color=200.0, bilateral_sigma_space=8.0,
        bilateral_iterations=1, white_balance_temp=5200, white_level=65535.0,
        gamma=2.4, out_dtype=np.uint16,
    )
    ok, png = cv2.imencode(".png", np.rint(bgr.astype(np.float32) / 257).astype(np.uint8))
    if not ok:
        raise ValueError(f"Could not encode PNG for {sources}")
    return png.tobytes()
