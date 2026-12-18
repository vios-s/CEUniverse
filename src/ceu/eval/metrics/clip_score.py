# MIT License — Copyright (c) 2026 CEUniverse authors
"""CLIP text-image alignment scorer (torchmetrics 100 * max(cos, 0) convention)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image


def _unwrap_features(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds"):
        return out.image_embeds
    if hasattr(out, "text_embeds"):
        return out.text_embeds
    raise TypeError(f"unsupported CLIP feature output type: {type(out)}")


class ClipScorer:
    """Compute mean CLIP score = 100 * max(cos(image, text), 0) per pair."""

    def __init__(
        self,
        model_id_or_path: str = "openai/clip-vit-large-patch14",
        device: str = "cpu",
        *,
        model: Any | None = None,
        image_processor: Any | None = None,
        tokenizer: Any | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id_or_path = model_id_or_path
        self.device = torch.device(device)
        if model is not None:
            self.model = model.to(self.device)
            self.image_processor = image_processor
            self.tokenizer = tokenizer
        else:
            from transformers import CLIPModel, CLIPProcessor

            self.model = CLIPModel.from_pretrained(
                model_id_or_path, local_files_only=local_files_only
            ).to(self.device)
            proc = CLIPProcessor.from_pretrained(model_id_or_path, local_files_only=local_files_only)
            self.image_processor = proc.image_processor
            self.tokenizer = proc.tokenizer
        self.model.eval()

    @torch.no_grad()
    def score_pairs(
        self,
        image_paths: list[str | Path],
        captions: list[str],
        *,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """CLIP score of each image with its caption. Returns ``n_images``, ``clip_score_mean`` and the per-pair ``scores``."""

        if len(image_paths) != len(captions):
            raise ValueError("image_paths and captions must have equal length")
        if not image_paths:
            raise ValueError("no images to score")

        scores: list[float] = []
        for start in range(0, len(image_paths), batch_size):
            end = start + batch_size
            imgs = [Image.open(p).convert("RGB") for p in image_paths[start:end]]
            caps = captions[start:end]

            px = self.image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
            tok = self.tokenizer(
                caps,
                padding=True,
                truncation=True,
                max_length=getattr(self.tokenizer, "model_max_length", 77),
                return_tensors="pt",
            )
            input_ids = tok["input_ids"].to(self.device)
            attention_mask = tok["attention_mask"].to(self.device)

            img_feat = _unwrap_features(self.model.get_image_features(pixel_values=px))
            txt_feat = _unwrap_features(
                self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            )
            img_feat = F.normalize(img_feat.float(), dim=-1)
            txt_feat = F.normalize(txt_feat.float(), dim=-1)
            cos = (img_feat * txt_feat).sum(dim=-1)
            batch_scores = 100.0 * torch.clamp(cos, min=0.0)
            scores.extend(float(s) for s in batch_scores.cpu().tolist())

        return {
            "model_id_or_path": self.model_id_or_path,
            "n_images": len(scores),
            "clip_score_mean": round(sum(scores) / len(scores), 6),
            "scores": scores,
        }
