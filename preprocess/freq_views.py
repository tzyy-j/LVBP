"""Frequency-view banks for LVBP multi-view image features.

Optimizations / fixes:
- fftshift DC aligned with h//2, w//2
- RGB 3-channel filtering (optional Y-only kept for old configs)
- FFT computed once per image, then multiple masks applied
- mask_type: disk (sigmoid soft circle) | gaussian | butterworth
- mf_params: mid-band rings (LP(hi)-LP(lo))
- hf_enhance_alpha: HF view = I + alpha * I_HF (not pure highpass)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

SOFT_TEMP = 2.0
IMG_SIZE = 224

LF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF6_RADII = (8.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF3_NEAR_ORIG_RADII = (8.0, 12.0, 16.0)
LVBP_KERNELS = [1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63]

# Exp2 radius tables
LF8_RADII = (6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 36.0, 56.0)
HF4_RADII = (12.0, 24.0, 36.0, 56.0)
LF9_RADII = (5.0, 7.0, 9.0, 12.0, 16.0, 20.0, 28.0, 40.0, 56.0)
HF3_RADII = (16.0, 32.0, 56.0)
LF4_RADII = (8.0, 16.0, 32.0, 56.0)
HF8_RADII = (6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 36.0, 56.0)
# mid band: (r_lo, r_hi) ring = LP(r_hi) - LP(r_lo)
MF4_BANDS = ((8.0, 16.0), (12.0, 24.0), (16.0, 36.0), (24.0, 56.0))
MF6_BANDS = ((6.0, 12.0), (8.0, 16.0), (12.0, 24.0), (16.0, 32.0), (24.0, 40.0), (32.0, 56.0))
LF6_RADII_REDESIGN = (5.0, 8.0, 12.0, 18.0, 28.0, 48.0)
HF6_RADII_REDESIGN = (5.0, 8.0, 12.0, 18.0, 28.0, 48.0)
LF10_RADII = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 28.0, 40.0, 56.0)
HF4_SPARSE = (12.0, 24.0, 36.0, 56.0)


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


def butterworth_lowpass_mask(dist: torch.Tensor, radius: float, order: float = 2.0) -> torch.Tensor:
    """Soft Butterworth LP: 1 / (1 + (r/r0)^(2n))."""
    r0 = max(float(radius), 1e-6)
    return 1.0 / (1.0 + (dist / r0).clamp_min(0.0) ** (2.0 * order))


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
        lf_params: Sequence,  # radii (disk/butter) or sigma_f / None (gaussian)
        hf_params: Sequence = (),
        mf_params: Sequence = (),  # list of (r_lo, r_hi) bandpass rings
        include_orig: bool = False,
        soft_temp: float = SOFT_TEMP,
        mask_type: str = "disk",  # disk | gaussian | butterworth
        channel_mode: str = "y",  # y | rgb
        butter_order: float = 2.0,
        hf_enhance_alpha: Optional[float] = None,  # if set: I + alpha * I_HF
    ):
        super().__init__()
        if mask_type not in ("disk", "gaussian", "butterworth"):
            raise ValueError(mask_type)
        if channel_mode not in ("y", "rgb"):
            raise ValueError(channel_mode)
        self.lf_params = list(lf_params)
        self.hf_params = list(hf_params)
        self.mf_params = [tuple(p) for p in mf_params]
        self.include_orig = include_orig
        self.soft_temp = soft_temp
        self.mask_type = mask_type
        self.channel_mode = channel_mode
        self.butter_order = float(butter_order)
        self.hf_enhance_alpha = None if hf_enhance_alpha is None else float(hf_enhance_alpha)

        keys: List[str] = [f"lf_{i}" for i in range(1, len(self.lf_params) + 1)]
        keys += [f"mf_{i}" for i in range(1, len(self.mf_params) + 1)]
        keys += [f"hf_{i}" for i in range(1, len(self.hf_params) + 1)]
        if include_orig:
            keys.append("orig")
        self.view_keys = keys

    def _make_lp_mask(self, dist: torch.Tensor, param) -> Optional[torch.Tensor]:
        if param is None:
            return None  # identity
        if self.mask_type == "disk":
            return soft_circular_mask(dist, float(param), self.soft_temp)
        if self.mask_type == "gaussian":
            return gaussian_spectral_mask(dist, float(param))
        return butterworth_lowpass_mask(dist, float(param), self.butter_order)

    def _make_mask(self, dist: torch.Tensor, param, highpass: bool = False) -> Optional[torch.Tensor]:
        m = self._make_lp_mask(dist, param)
        if m is None:
            return None
        if highpass:
            m = 1.0 - m
        return m

    def _make_band_mask(self, dist: torch.Tensor, band: Tuple[float, float]) -> torch.Tensor:
        r_lo, r_hi = float(band[0]), float(band[1])
        if r_hi < r_lo:
            r_lo, r_hi = r_hi, r_lo
        m_hi = self._make_lp_mask(dist, r_hi)
        m_lo = self._make_lp_mask(dist, r_lo)
        assert m_hi is not None and m_lo is not None
        return (m_hi - m_lo).clamp(0.0, 1.0)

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
            fallback = rgb
        else:
            ycbcr = rgb_to_ycbcr(rgb)
            y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
            x = y * 255.0 - 128.0
            f = _fft_centered(x)
            fallback = y

            def rebuild(filtered_y: torch.Tensor) -> torch.Tensor:
                return ycbcr_to_rgb(torch.cat([filtered_y, cb, cr], dim=1))

        out: Dict[str, torch.Tensor] = {}
        for i, p in enumerate(self.lf_params, start=1):
            mask = self._make_mask(dist, p, highpass=False)
            filt = self._filter_from_spectrum(f, mask, fallback)
            out[f"lf_{i}"] = rebuild(filt) if self.channel_mode == "y" else filt

        for i, band in enumerate(self.mf_params, start=1):
            mask = self._make_band_mask(dist, band)
            filt = self._filter_from_spectrum(f, mask, fallback)
            out[f"mf_{i}"] = rebuild(filt) if self.channel_mode == "y" else filt

        for i, p in enumerate(self.hf_params, start=1):
            mask = self._make_mask(dist, p, highpass=True)
            filt = self._filter_from_spectrum(f, mask, fallback)
            view = rebuild(filt) if self.channel_mode == "y" else filt
            if self.hf_enhance_alpha is not None:
                # ⑱: I + alpha * I_HF (not pure highpass)
                view = (rgb + self.hf_enhance_alpha * view).clamp(0.0, 1.0)
            out[f"hf_{i}"] = view

        if self.include_orig:
            out["orig"] = rgb
        return out


def _base_cfg(
    feature_tag: str,
    lf_params,
    hf_params=(),
    mf_params=(),
    include_orig: bool = False,
    mask_type: str = "disk",
    channel_mode: str = "rgb",
    hf_enhance_alpha=None,
    butter_order: float = 2.0,
    desc: str = "",
) -> dict:
    return {
        "feature_tag": feature_tag,
        "lf_params": lf_params,
        "hf_params": hf_params,
        "mf_params": mf_params,
        "include_orig": include_orig,
        "mask_type": mask_type,
        "channel_mode": channel_mode,
        "hf_enhance_alpha": hf_enhance_alpha,
        "butter_order": butter_order,
        "desc": desc,
    }


EXPERIMENT_CONFIGS = {
    # ---- P0 / attribution ----
    "rgb_gauss_lf12": _base_cfg(
        "MultiFreq_rgb_gauss_lf12_RN50",
        None,
        mask_type="gaussian",
        desc="P0: RGB 3ch + 12 Gaussian spectral lowpass (LVBP kernels)",
    ),
    "rgb_disk_lf6_hf6": _base_cfg(
        "MultiFreq_rgb_disk_lf6_hf6_RN50",
        LF6_RADII,
        HF6_RADII,
        desc="⑥: RGB disk Sigmoid 6LF+6HF",
    ),
    "y_gauss_lf12": _base_cfg(
        "MultiFreq_y_gauss_lf12_RN50",
        None,
        mask_type="gaussian",
        channel_mode="y",
        desc="Exp7: Y-only + 12 Gaussian spectral lowpass",
    ),
    "lf6_hf6_orig": _base_cfg(
        "MultiFreq_lf6_hf6_orig_RN50",
        LF6_RADII,
        HF6_RADII,
        include_orig=True,
        channel_mode="y",
        desc="legacy Y-only 6LF+6HF+orig",
    ),
    "lf6_hf3": _base_cfg(
        "MultiFreq_lf6_hf3_RN50",
        LF6_RADII,
        HF3_NEAR_ORIG_RADII,
        channel_mode="y",
        desc="legacy Y-only 6LF+3HF",
    ),
    "lf12": _base_cfg(
        "MultiFreq_lf12_RN50",
        None,
        channel_mode="y",
        desc="legacy Y-only disk LF12",
    ),
    # ---- Exp1: original MultiBlur (train only; features already extracted) ----
    "multiblur": {
        "feature_tag": "MultiBlur_RN50",
        "lf_params": (),
        "hf_params": (),
        "mf_params": (),
        "include_orig": False,
        "mask_type": "disk",
        "channel_mode": "rgb",
        "hf_enhance_alpha": None,
        "butter_order": 2.0,
        "desc": "1.1: original LVBP MultiBlur x12 (reuse offline .pt)",
        "is_multiblur": True,
    },
    # ---- Exp2 line A: fixed total=12 ----
    "rgb_disk_lf8_hf4": _base_cfg(
        "MultiFreq_rgb_disk_lf8_hf4_RN50",
        LF8_RADII,
        HF4_RADII,
        desc="2.1.a: 8LF+4HF (偏 LF)",
    ),
    "rgb_disk_lf9_hf3": _base_cfg(
        "MultiFreq_rgb_disk_lf9_hf3_RN50",
        LF9_RADII,
        HF3_RADII,
        desc="2.2.a: 9LF+3HF",
    ),
    "rgb_disk_lf4_hf8": _base_cfg(
        "MultiFreq_rgb_disk_lf4_hf8_RN50",
        LF4_RADII,
        HF8_RADII,
        desc="2.3.a: 4LF+8HF (偏 HF)",
    ),
    "rgb_disk_lf4_mf4_hf4": _base_cfg(
        "MultiFreq_rgb_disk_lf4_mf4_hf4_RN50",
        LF4_RADII,
        HF4_RADII,
        mf_params=MF4_BANDS,
        desc="2.4.a: 4LF+4MF+4HF (MF=bandpass rings)",
    ),
    # ---- Exp2 line B: variable total ----
    "rgb_disk_lf6_hf4": _base_cfg(
        "MultiFreq_rgb_disk_lf6_hf4_RN50",
        LF6_RADII,
        HF4_SPARSE,
        desc="2.5.a: 6LF+4HF (10 views)",
    ),
    "rgb_disk_lf10_hf6": _base_cfg(
        "MultiFreq_rgb_disk_lf10_hf6_RN50",
        LF10_RADII,
        HF6_RADII,
        desc="2.6.a: 10LF+6HF (16 views)",
    ),
    "rgb_disk_lf8_hf6": _base_cfg(
        "MultiFreq_rgb_disk_lf8_hf6_RN50",
        LF8_RADII,
        HF6_RADII,
        desc="2.7.a: 8LF+6HF (14 views)",
    ),
    "rgb_disk_lf6_hf8": _base_cfg(
        "MultiFreq_rgb_disk_lf6_hf8_RN50",
        LF6_RADII,
        HF8_RADII,
        desc="2.8.a: 6LF+8HF (14 views, 偏 HF)",
    ),
    # ---- Exp2 line C: same 6+6, change filter ----
    "rgb_disk_lf6_hf6_redesign": _base_cfg(
        "MultiFreq_rgb_disk_lf6_hf6_redesign_RN50",
        LF6_RADII_REDESIGN,
        HF6_RADII_REDESIGN,
        desc="2.9.a: 6+6 redesigned cutoff radii",
    ),
    "rgb_butter_lf6_hf6": _base_cfg(
        "MultiFreq_rgb_butter_lf6_hf6_RN50",
        LF6_RADII,
        HF6_RADII,
        mask_type="butterworth",
        butter_order=2.0,
        desc="2.10.a: 6+6 Butterworth LP/HP instead of Sigmoid disk",
    ),
    "rgb_disk_lf6_hf6_enhance": _base_cfg(
        "MultiFreq_rgb_disk_lf6_hf6_enhance_RN50",
        LF6_RADII,
        HF6_RADII,
        hf_enhance_alpha=0.5,
        desc="2.11.a / ⑱: 6LF + 6x(I+0.5*I_HF)",
    ),
    # ---- Exp2 supplement: push LF count / MF ----
    "rgb_disk_lf12_hf6": _base_cfg(
        "MultiFreq_rgb_disk_lf12_hf6_RN50",
        None,  # LVBP 12 radii via get_experiment_config
        HF6_RADII,
        desc="2.12: 12LF(LVBP radii)+6HF (18 views)",
    ),
    "rgb_disk_lf12_hf8": _base_cfg(
        "MultiFreq_rgb_disk_lf12_hf8_RN50",
        None,
        HF8_RADII,
        desc="2.13: 12LF(LVBP radii)+8HF (20 views)",
    ),
    "rgb_disk_lf6_mf6_hf6": _base_cfg(
        "MultiFreq_rgb_disk_lf6_mf6_hf6_RN50",
        LF6_RADII,
        HF6_RADII,
        mf_params=MF6_BANDS,
        desc="2.14: 6LF+6MF+6HF (18 views)",
    ),
}


def get_experiment_config(name: str) -> dict:
    if name not in EXPERIMENT_CONFIGS:
        raise KeyError(f"Unknown config {name}. Choose from {list(EXPERIMENT_CONFIGS)}")
    cfg = dict(EXPERIMENT_CONFIGS[name])
    if cfg.get("is_multiblur"):
        return cfg
    if cfg["lf_params"] is None:
        if cfg["mask_type"] == "gaussian":
            cfg["lf_params"] = lvbp_lf12_gauss_sigma_f()
        else:
            cfg["lf_params"] = lvbp_lf12_radii()
    cfg.setdefault("mf_params", ())
    cfg.setdefault("hf_enhance_alpha", None)
    cfg.setdefault("butter_order", 2.0)
    return cfg


def build_bank(name: str) -> FreqViewBank:
    cfg = get_experiment_config(name)
    if cfg.get("is_multiblur"):
        raise ValueError("multiblur has no FreqViewBank; reuse offline MultiBlur_RN50_*.pt")
    return FreqViewBank(
        lf_params=cfg["lf_params"],
        hf_params=cfg["hf_params"],
        mf_params=cfg.get("mf_params") or (),
        include_orig=cfg["include_orig"],
        mask_type=cfg["mask_type"],
        channel_mode=cfg["channel_mode"],
        butter_order=cfg.get("butter_order", 2.0),
        hf_enhance_alpha=cfg.get("hf_enhance_alpha"),
    )


def view_keys(name: str) -> List[str]:
    if name == "multiblur":
        # Prefer peeking .pt on train side; fallback to LVBP kernel strings.
        return [str(k) for k in LVBP_KERNELS]
    return build_bank(name).view_keys


def list_configs() -> List[str]:
    return list(EXPERIMENT_CONFIGS.keys())
