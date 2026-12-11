"""Y-channel FFT low/high-pass views + experiment configs."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

SOFT_TEMP = 2.0
IMG_SIZE = 224

# Previous trial: 6 LF + 6 HF (small r = stronger lowpass / milder highpass for HF=1-mask)
LF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
# HF near-original: small cutoff => only remove a little DC => closer to natural image
HF3_NEAR_ORIG_RADII = (8.0, 12.0, 16.0)


def opencv_gauss_sigma(ksize: int) -> float:
    """OpenCV GaussianBlur sigma when sigmaX=0."""
    return 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8


def lvbp_kernel_to_radius(ksize: int, n: int = IMG_SIZE) -> float:
    """Map LVBP Gaussian kernel to approximate fftshift lowpass radius."""
    if ksize <= 1:
        # identity / near-original: almost full pass
        return float(n // 2)
    sigma = max(opencv_gauss_sigma(ksize), 1e-3)
    return float(n / (2.0 * math.pi * sigma))


def lvbp_lf12_radii() -> List[float]:
    """12 LF radii following LVBP kernels [1,3,9,...,63]; sharp end first (large r)."""
    kernels = [1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63]
    # dense near original in kernel space (1 then 3), then +6
    return [lvbp_kernel_to_radius(k) for k in kernels]


def _meshgrid_center(h: int, w: int, device: torch.device) -> torch.Tensor:
    y = torch.arange(h, dtype=torch.float32, device=device) - (h - 1) / 2.0
    x = torch.arange(w, dtype=torch.float32, device=device) - (w - 1) / 2.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.sqrt(xx ** 2 + yy ** 2)


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) / 1.772 + 0.5
    cr = (r - y) / 1.402 + 0.5
    return torch.cat([y, cb, cr], dim=1).clamp(0.0, 1.0)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def soft_circular_mask(dist: torch.Tensor, radius: float, temperature: float = SOFT_TEMP) -> torch.Tensor:
    return torch.sigmoid((radius - dist) / temperature)


def amp_filter_y(y01: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    ch = y01.clamp(0.0, 1.0) * 255.0 - 128.0
    f = torch.fft.fftshift(torch.fft.fft2(ch, dim=(-2, -1)), dim=(-2, -1))
    amp = torch.abs(f)
    phase = torch.angle(f)
    f_new = torch.polar(amp * mask, phase)
    f_new = torch.fft.ifftshift(f_new, dim=(-2, -1))
    y_back = torch.fft.ifft2(f_new, dim=(-2, -1)).real
    return ((y_back + 128.0) / 255.0).clamp(0.0, 1.0)


class FreqViewBank(nn.Module):
    def __init__(
        self,
        lf_radii: Sequence[float],
        hf_radii: Sequence[float] = (),
        include_orig: bool = False,
        soft_temp: float = SOFT_TEMP,
    ):
        super().__init__()
        self.lf_radii = [float(r) for r in lf_radii]
        self.hf_radii = [float(r) for r in hf_radii]
        self.include_orig = include_orig
        self.soft_temp = soft_temp
        keys: List[str] = [f"lf_{i}" for i in range(1, len(self.lf_radii) + 1)]
        keys += [f"hf_{i}" for i in range(1, len(self.hf_radii) + 1)]
        if include_orig:
            keys.append("orig")
        self.view_keys = keys

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        if rgb.dim() != 4 or rgb.size(1) != 3:
            raise ValueError(f"Expected (B,3,H,W), got {tuple(rgb.shape)}")
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        _, _, h, w = rgb.shape
        dist = _meshgrid_center(h, w, rgb.device)

        ycbcr = rgb_to_ycbcr(rgb)
        y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]

        out: Dict[str, torch.Tensor] = {}
        for i, r in enumerate(self.lf_radii, start=1):
            mask = soft_circular_mask(dist, r, self.soft_temp)
            y_f = amp_filter_y(y, mask)
            out[f"lf_{i}"] = ycbcr_to_rgb(torch.cat([y_f, cb, cr], dim=1))

        for i, r in enumerate(self.hf_radii, start=1):
            mask = 1.0 - soft_circular_mask(dist, r, self.soft_temp)
            y_f = amp_filter_y(y, mask)
            out[f"hf_{i}"] = ycbcr_to_rgb(torch.cat([y_f, cb, cr], dim=1))

        if self.include_orig:
            out["orig"] = rgb
        return out


# name -> (feature_tag, bank kwargs, view_keys helper via bank)
EXPERIMENT_CONFIGS = {
    # ① 6LF + 6HF + orig
    "lf6_hf6_orig": {
        "feature_tag": "MultiFreq_lf6_hf6_orig_RN50",
        "lf_radii": LF6_RADII,
        "hf_radii": HF6_RADII,
        "include_orig": True,
        "desc": "6 lowpass + 6 highpass + original",
    },
    # ② 6LF + 3HF(near orig)
    "lf6_hf3": {
        "feature_tag": "MultiFreq_lf6_hf3_RN50",
        "lf_radii": LF6_RADII,
        "hf_radii": HF3_NEAR_ORIG_RADII,
        "include_orig": False,
        "desc": "6 lowpass + 3 mild highpass (near-original)",
    },
    # ③ 12 LF following LVBP kernel ladder
    "lf12": {
        "feature_tag": "MultiFreq_lf12_RN50",
        "lf_radii": None,  # filled at runtime
        "hf_radii": (),
        "include_orig": False,
        "desc": "12 lowpass mapped from LVBP kernels [1,3,9,...,63]",
    },
}


def get_experiment_config(name: str) -> dict:
    if name not in EXPERIMENT_CONFIGS:
        raise KeyError(f"Unknown config {name}. Choose from {list(EXPERIMENT_CONFIGS)}")
    cfg = dict(EXPERIMENT_CONFIGS[name])
    if cfg["lf_radii"] is None:
        cfg["lf_radii"] = lvbp_lf12_radii()
    return cfg


def build_bank(name: str) -> FreqViewBank:
    cfg = get_experiment_config(name)
    return FreqViewBank(
        lf_radii=cfg["lf_radii"],
        hf_radii=cfg["hf_radii"],
        include_orig=cfg["include_orig"],
    )


def view_keys(name: str) -> List[str]:
    return build_bank(name).view_keys
