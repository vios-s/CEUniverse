# MIT License — Copyright (c) 2026 CEUniverse authors
"""FID computation and Inception feature-stat persistence (clean-fid legacy_pytorch mode)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from scipy import linalg


def frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Frechet distance between two Gaussians N(mu1, sigma1) and N(mu2, sigma2)."""
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    mu2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            max_imag = float(np.max(np.abs(covmean.imag)))
            if max_imag > 1e-2:
                raise ValueError(f"imaginary component in sqrtm too large: {max_imag}")
        covmean = covmean.real

    tr_covmean = float(np.trace(covmean))
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def default_inception_extractor(device: str = "cpu", mode: str = "legacy_pytorch") -> Callable[[torch.Tensor], torch.Tensor]:
    """Build clean-fid InceptionV3 feature extractor (downloads ~100 MB weights on first use)."""
    from cleanfid.features import build_feature_extractor

    dev = torch.device(device)
    model = build_feature_extractor(mode=mode, device=dev, use_dataparallel=False)

    def _extract(batch: torch.Tensor) -> torch.Tensor:
        # clean-fid feature extractor expects uint8/float [0..255] NCHW tensor
        with torch.no_grad():
            return model(batch.to(dev))

    return _extract


def compute_stats(
    image_paths: list[str | Path],
    extractor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    image_size: int | None = None,
    mode: str = "legacy_pytorch",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features over image_paths and return (mu, sigma) in float64."""
    if len(image_paths) < 2:
        raise ValueError("FID stats require at least 2 images")
    resizer = None
    if extractor is None:
        from cleanfid.resize import build_resizer

        fn = default_inception_extractor(device=device, mode=mode)
        if image_size is None:
            resizer = build_resizer(mode)
    else:
        fn = extractor

    feats: list[np.ndarray] = []
    for start in range(0, len(image_paths), batch_size):
        imgs = []
        for p in image_paths[start : start + batch_size]:
            im = Image.open(p).convert("RGB")
            if image_size is not None:
                im = im.resize((image_size, image_size), Image.BICUBIC)
                arr = np.asarray(im, dtype=np.float32)  # [H, W, 3] in [0, 255]
            elif resizer is not None:
                arr = np.asarray(resizer(np.asarray(im)), dtype=np.float32)
            else:
                arr = np.asarray(im, dtype=np.float32)
            imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch = torch.stack(imgs, dim=0)
        out = fn(batch)
        feats.append(out.detach().cpu().numpy().astype(np.float64))

    all_feats = np.concatenate(feats, axis=0)
    mu = np.mean(all_feats, axis=0)
    sigma = np.cov(all_feats, rowvar=False)
    return mu, sigma


def list_images(folder: str | Path) -> list[Path]:
    """PNG and JPEG files in ``folder``, sorted."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def save_stats(path: str | Path, mu: np.ndarray, sigma: np.ndarray) -> Path:
    """Save FID statistics as an .npz file and return its path."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, mu=mu, sigma=sigma)
    return dest


def load_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load FID statistics saved by ``save_stats``."""
    data = np.load(path)
    return data["mu"], data["sigma"]


def compute_fid(
    source_a: tuple[np.ndarray, np.ndarray] | list[str | Path] | str | Path,
    source_b: tuple[np.ndarray, np.ndarray] | list[str | Path] | str | Path,
    *,
    extractor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    batch_size: int = 32,
    device: str = "cpu",
) -> float:
    """Compute FID between two sources (either precomputed (mu, sigma), .npz path, or image paths)."""

    def _resolve(src: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(src, (str, Path)):
            p = Path(src)
            if p.is_file() and p.suffix == ".npz":
                return load_stats(p)
            if p.is_dir():
                return compute_stats(list_images(p), extractor=extractor, batch_size=batch_size, device=device)
            raise FileNotFoundError(f"unsupported FID source path: {p}")
        if isinstance(src, tuple) and len(src) == 2:
            return src
        if isinstance(src, list):
            return compute_stats(src, extractor=extractor, batch_size=batch_size, device=device)
        raise TypeError(f"unsupported FID source type: {type(src)}")

    mu1, s1 = _resolve(source_a)
    mu2, s2 = _resolve(source_b)
    return frechet_distance(mu1, s1, mu2, s2)
