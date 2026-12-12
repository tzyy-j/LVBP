"""Frequency-view banks for LVBP multi-view image features.

Optimizations / fixes:
- fftshift DC aligned with h//2, w//2
- RGB 3-channel filtering (optional Y-only kept for old configs)
- FFT computed once per image, then multiple masks applied
- mask_type: disk (sigmoid soft circle) | gaussian (spectral Gaussian)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

SOFT_TEMP = 2.0
IMG_SIZE = 224

LF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF3_NEAR_ORIG_RADII = (8.0, 12.0, 16.0)
LVBP_KERNELS = [1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63]


def opencv_gauss_sigma(ksize: int) -> float:
    """OpenCV GaussianBlur sigma when sigmaX=0."""
    return 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8


def lvbp_kernel_to_radius(ksize: int, n: int = IMG_SIZE) -> float:
    """Map LVBP kernel to approx fftshift radius (for disk / legacy)."""
    if ksize <= 1:
        return float(n // 2)
    sigma = max(opencv_gauss_sigma(ksize), 1e-3)
    return float(n / (2.0 * math.pi * sigma))


def lvbp_lf12_radii() -> List[float]:
    return [lvbp_kernel_to_radius(k) for k in LVBP_KERNELS]


def lvbp_lf12_gauss_sigma_f(n: int = IMG_SIZE) -> List[Optional[float]]:
    """
    Spectral Gaussian sigma_f for each LVBP kernel.
    None means identity (k=1): return original RGB without filtering.
    sigma_f = n / (2*pi*sigma_s)  (fftshift pixel units).
    """
    out: List[Optional[float]] = []
    for k in LVBP_KERNELS:
        if k <= 1:
            out.append(None)
            continue
        sigma_s = max(opencv_gauss_sigma(k), 1e-3)
        out.append(float(n / (2.0 * math.pi * sigma_s)))
    return out


def _meshgrid_center(h: int, w: int, device: torch.device) -> torch.Tensor:
    # Align DC with torch.fft.fftshift for even sizes (center at h//2, w//2)
    y = torch.arange(h, dtype=torch.float32, device=device) - (h // 2)
    x = torch.arange(w, dtype=torch.float32, device=device) - (w // 2)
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


def gaussian_spectral_mask(dist: torch.Tensor, sigma_f: float) -> torch.Tensor:
    sf2 = max(float(sigma_f), 1e-6) ** 2
    return torch.exp(-(dist ** 2) / (2.0 * sf2))


def _fft_centered(x: torch.Tensor) -> torch.Tensor:
    """x (B,C,H,W) real -> complex fftshifted spectrum."""
    return torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))


def _ifft_centered(f: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1)), dim=(-2, -1)).real


def apply_real_mask_to_spectrum(f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Multiply complex spectrum by real mask (keeps phase)."""
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    return f * mask


class FreqViewBank(nn.Module):
    def __init__(
        self,
        lf_params: Sequence,  # radii (disk) or sigma_f / None (gaussian)
        hf_params: Sequence = (),
        include_orig: bool = False,
        soft_temp: float = SOFT_TEMP,
        mask_type: str = "disk",  # disk | gaussian
        channel_mode: str = "y",  # y | rgb
    ):
        super().__init__()
        if mask_type not in ("disk", "gaussian"):
            raise ValueError(mask_type)
        if channel_mode not in ("y", "rgb"):
            raise ValueError(channel_mode)
        self.lf_params = list(lf_params)
        self.hf_params = list(hf_params)
        self.include_orig = include_orig
        self.soft_temp = soft_temp
        self.mask_type = mask_type
        self.channel_mode = channel_mode

        keys: List[str] = [f"lf_{i}" for i in range(1, len(self.lf_params) + 1)]
        keys += [f"hf_{i}" for i in range(1, len(self.hf_params) + 1)]
        if include_orig:
            keys.append("orig")
        self.view_keys = keys

    def _make_mask(self, dist: torch.Tensor, param, highpass: bool = False) -> Optional[torch.Tensor]:
        if param is None:
            return None  # identity
        if self.mask_type == "disk":
            m = soft_circular_mask(dist, float(param), self.soft_temp)
        else:
            m = gaussian_spectral_mask(dist, float(param))
        if highpass:
            m = 1.0 - m
        return m

    def _filter_from_spectrum(self, f: torch.Tensor, mask: Optional[torch.Tensor], rgb_fallback: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return rgb_fallback
        f2 = apply_real_mask_to_spectrum(f, mask)
        out = _ifft_centered(f2)
        return ((out + 128.0) / 255.0).clamp(0.0, 1.0)

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        if rgb.dim() != 4 or rgb.size(1) != 3:
            raise ValueError(f"Expected (B,3,H,W), got {tuple(rgb.shape)}")
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        _, _, h, w = rgb.shape
        dist = _meshgrid_center(h, w, rgb.device)

        if self.channel_mode == "rgb":
            x = rgb * 255.0 - 128.0
            f = _fft_centered(x)  # (B,3,H,W) once
            rebuild = lambda filtered: filtered
        else:
            ycbcr = rgb_to_ycbcr(rgb)
            y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
            x = y * 255.0 - 128.0
            f = _fft_centered(x)

            def rebuild(filtered_y: torch.Tensor) -> torch.Tensor:
                return ycbcr_to_rgb(torch.cat([filtered_y, cb, cr], dim=1))

        out: Dict[str, torch.Tensor] = {}
        for i, p in enumerate(self.lf_params, start=1):
            mask = self._make_mask(dist, p, highpass=False)
            filt = self._filter_from_spectrum(f, mask, rgb if self.channel_mode == "rgb" else y)
            out[f"lf_{i}"] = rebuild(filt) if self.channel_mode == "y" else filt

        for i, p in enumerate(self.hf_params, start=1):
            mask = self._make_mask(dist, p, highpass=True)
            filt = self._filter_from_spectrum(f, mask, rgb if self.channel_mode == "rgb" else y)
            out[f"hf_{i}"] = rebuild(filt) if self.channel_mode == "y" else filt

        if self.include_orig:
            out["orig"] = rgb
        return out


EXPERIMENT_CONFIGS = {
    # ---- P0 / attribution (new) ----
    "rgb_gauss_lf12": {
        "feature_tag": "MultiFreq_rgb_gauss_lf12_RN50",
        "lf_params": None,  # filled: gauss sigma_f list
        "hf_params": (),
        "include_orig": False,
        "mask_type": "gaussian",
        "channel_mode": "rgb",
        "desc": "P0: RGB 3ch + 12 Gaussian spectral lowpass (LVBP kernels)",
    },
    "rgb_disk_lf6_hf6": {
        "feature_tag": "MultiFreq_rgb_disk_lf6_hf6_RN50",
        "lf_params": LF6_RADII,
        "hf_params": HF6_RADII,
        "include_orig": False,
        "mask_type": "disk",
        "channel_mode": "rgb",
        "desc": "Attribution: RGB 3ch + original 6 disk LF + 6 disk HF",
    },
    # ---- exp7: Y-only + Gaussian LF12 (contrast vs legacy disk lf12) ----
    "y_gauss_lf12": {
        "feature_tag": "MultiFreq_y_gauss_lf12_RN50",
        "lf_params": None,  # same gauss sigma_f ladder as rgb_gauss_lf12
        "hf_params": (),
        "include_orig": False,
        "mask_type": "gaussian",
        "channel_mode": "y",
        "desc": "Exp7: Y-only + 12 Gaussian spectral lowpass (vs legacy disk lf12)",
    },
    # ---- legacy Y-only (kept) ----
    "lf6_hf6_orig": {
        "feature_tag": "MultiFreq_lf6_hf6_orig_RN50",
        "lf_params": LF6_RADII,
        "hf_params": HF6_RADII,
        "include_orig": True,
        "mask_type": "disk",
        "channel_mode": "y",
        "desc": "legacy Y-only 6LF+6HF+orig",
    },
    "lf6_hf3": {
        "feature_tag": "MultiFreq_lf6_hf3_RN50",
        "lf_params": LF6_RADII,
        "hf_params": HF3_NEAR_ORIG_RADII,
        "include_orig": False,
        "mask_type": "disk",
        "channel_mode": "y",
        "desc": "legacy Y-only 6LF+3HF",
    },
    "lf12": {
        "feature_tag": "MultiFreq_lf12_RN50",
        "lf_params": None,
        "hf_params": (),
        "include_orig": False,
        "mask_type": "disk",
        "channel_mode": "y",
        "desc": "legacy Y-only disk LF12",
    },
}


def get_experiment_config(name: str) -> dict:
    if name not in EXPERIMENT_CONFIGS:
        raise KeyError(f"Unknown config {name}. Choose from {list(EXPERIMENT_CONFIGS)}")
    cfg = dict(EXPERIMENT_CONFIGS[name])
    if cfg["lf_params"] is None:
        if cfg["mask_type"] == "gaussian":
            cfg["lf_params"] = lvbp_lf12_gauss_sigma_f()
        else:
            cfg["lf_params"] = lvbp_lf12_radii()
    return cfg


def build_bank(name: str) -> FreqViewBank:
    cfg = get_experiment_config(name)
    return FreqViewBank(
        lf_params=cfg["lf_params"],
        hf_params=cfg["hf_params"],
        include_orig=cfg["include_orig"],
        mask_type=cfg["mask_type"],
        channel_mode=cfg["channel_mode"],
    )


def view_keys(name: str) -> List[str]:
    return build_bank(name).view_keys
