# MIT License — Copyright (c) 2026 CEUniverse authors
"""Imagenette top-1 ResNet-50 evaluator (no downloads during offline unit tests)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image

IMAGENETTE_TO_IMAGENET_IDX: dict[str, int] = {
    "tench": 0,
    "English springer": 217,
    "cassette player": 482,
    "chain saw": 491,
    "church": 497,
    "French horn": 566,
    "garbage truck": 569,
    "gas pump": 571,
    "golf ball": 574,
    "parachute": 701,
}

_CANONICAL_BY_LOWER: dict[str, str] = {k.lower(): k for k in IMAGENETTE_TO_IMAGENET_IDX}


def canonicalize_imagenette_label(label: str) -> str:
    """Normalize an Imagenette class name (matching case-insensitively) or raise ValueError."""
    raw = label.strip()
    if raw in IMAGENETTE_TO_IMAGENET_IDX:
        return raw
    canon = _CANONICAL_BY_LOWER.get(raw.lower())
    if canon is None:
        raise ValueError(f"unknown Imagenette class: {label!r}")
    return canon


def default_imagenet_preprocess() -> Callable[[Image.Image], torch.Tensor]:
    """Standard ImageNet ResNet-50 evaluation transform (Resize(256) + CenterCrop(224) + Normalize)."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class ImagenetteClassifier:
    """Evaluate generated Imagenette images with ResNet-50 top-1 ImageNet classification."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        model: torch.nn.Module | None = None,
        preprocess: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.device = torch.device(device)
        if model is None:
            from torchvision.models import ResNet50_Weights, resnet50

            weights = ResNet50_Weights.IMAGENET1K_V1
            loaded = resnet50(weights=weights)
            self.preprocess = preprocess if preprocess is not None else weights.transforms()
            self.model = loaded.to(self.device).eval()
        else:
            self.model = model.to(self.device).eval()
            self.preprocess = preprocess if preprocess is not None else default_imagenet_preprocess()

    @torch.no_grad()
    def score_images(
        self,
        image_paths: list[str | Path],
        labels: list[str],
        *,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Top-1 accuracy of the classifier against each image's Imagenette label, overall and per class."""

        if len(image_paths) != len(labels):
            raise ValueError(
                f"image_paths length ({len(image_paths)}) != labels length ({len(labels)})"
            )
        if not image_paths:
            raise ValueError("image_paths must be non-empty")

        canonical_labels = [canonicalize_imagenette_label(lbl) for lbl in labels]
        total_by_class: Counter[str] = Counter()
        correct_by_class: Counter[str] = Counter()
        per_image: list[dict[str, Any]] = []

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch_labels = canonical_labels[start : start + batch_size]
            tensors = [self.preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
            batch = torch.stack(tensors, dim=0).to(self.device)
            logits = self.model(batch)
            preds = logits.argmax(dim=-1).detach().cpu().tolist()

            for p, lbl, pred_idx in zip(batch_paths, batch_labels, preds):
                target_idx = IMAGENETTE_TO_IMAGENET_IDX[lbl]
                is_correct = int(pred_idx) == int(target_idx)
                total_by_class[lbl] += 1
                if is_correct:
                    correct_by_class[lbl] += 1
                per_image.append(
                    {
                        "path": str(p),
                        "label": lbl,
                        "target_idx": target_idx,
                        "pred_idx": int(pred_idx),
                        "correct": is_correct,
                    }
                )

        n_images = len(image_paths)
        n_correct = sum(correct_by_class.values())
        per_class_accuracy = {
            cls_name: round(correct_by_class[cls_name] / total_by_class[cls_name], 6)
            for cls_name in IMAGENETTE_TO_IMAGENET_IDX
            if total_by_class[cls_name] > 0
        }
        return {
            "n_images": n_images,
            "n_correct": n_correct,
            "overall_accuracy": round(n_correct / n_images, 6),
            "per_class_accuracy": per_class_accuracy,
            "per_class_counts": {
                cls_name: {
                    "correct": correct_by_class[cls_name],
                    "total": total_by_class[cls_name],
                }
                for cls_name in IMAGENETTE_TO_IMAGENET_IDX
                if total_by_class[cls_name] > 0
            },
            "per_image": per_image,
        }
