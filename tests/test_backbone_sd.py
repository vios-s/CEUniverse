# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for SDUNetBackbone: encoding, parameter roles, attention capture, sampling, and traversal parity."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from ceu.backbones.base import load_backbone
from ceu.spec import BackboneRef


def _erase_eval_cross_attn_order(unet: nn.Module) -> list[nn.Module]:
    """Independent transcription of erase-eval / uce_rebuild.py block traversal order."""
    layers: list[nn.Module] = []
    for name, net in unet.named_children():
        if "up" in name or "down" in name:
            for block in net:
                if "Cross" in block.__class__.__name__:
                    for attn in block.attentions:
                        layers += [t.attn2 for t in attn.transformer_blocks]
        if "mid" in name:
            for attn in net.attentions:
                layers += [t.attn2 for t in attn.transformer_blocks]
    return layers


def test_encode_and_encode_from_embeddings_parity(tiny_bb) -> None:
    prompts = ["a photo of a cat", "", "andy warhol pop art"]
    cond = tiny_bb.encode(prompts, grad=False)
    assert cond.tokens.shape == (3, 77, 32)
    assert cond.pooled is None
    assert cond.mask.shape == (3, 77)
    assert torch.equal(cond.eot_index, cond.mask.sum(dim=1) - 1)

    embeds, ids, mask = tiny_bb.token_embeddings(prompts)
    cond2 = tiny_bb.encode_from_embeddings(embeds, ids, mask)
    max_diff = float((cond.tokens - cond2.tokens).abs().max().item())
    assert max_diff <= 1e-5, f"encode_from_embeddings diff {max_diff}"

    # Verify gradients flow through encode_from_embeddings
    embeds_req = embeds.detach().clone().requires_grad_(True)
    cond_grad = tiny_bb.encode_from_embeddings(embeds_req, ids, mask)
    cond_grad.tokens.sum().backward()
    assert embeds_req.grad is not None and torch.isfinite(embeds_req.grad).all()


def test_edit_targets_and_role_partitions(tiny_bb) -> None:
    kv = tiny_bb.edit_targets("text_kv")
    ca_layers = tiny_bb.cross_attn_layers()
    assert len(kv) == 2 * len(ca_layers)
    assert len(kv) > 0
    for mod in kv.values():
        assert isinstance(mod, nn.Linear)
        assert mod.bias is None

    # Traversal order matches erase-eval transcription and name discovery set
    ref_order = _erase_eval_cross_attn_order(tiny_bb.unet)
    assert len(ca_layers) == len(ref_order)
    assert all(a is b for a, b in zip(ca_layers, ref_order))
    named_attn2 = [m for n, m in tiny_bb.unet.named_modules() if n.endswith("attn2")]
    assert {id(m) for m in ca_layers} == {id(m) for m in named_attn2}

    p_kv = set(tiny_bb.parameters("text_kv"))
    p_attn = set(tiny_bb.parameters("text_attn"))
    p_non = set(tiny_bb.parameters("non_text"))
    p_all = set(tiny_bb.parameters("all"))
    p_te = set(tiny_bb.parameters("text_encoder"))

    assert p_kv < p_attn
    assert p_non.isdisjoint(p_attn)
    assert (p_non | p_attn) == p_all
    assert len(p_te) > 0 and p_te.isdisjoint(p_all)


def test_predict_add_noise_and_denoise_to(tiny_bb) -> None:
    assert tiny_bb.target_space == "eps"
    cond = tiny_bb.encode(["a photo of a cat", ""])
    x0 = torch.randn(2, 4, 8, 8, generator=torch.Generator("cpu").manual_seed(1))
    eps = torch.randn(2, 4, 8, 8, generator=torch.Generator("cpu").manual_seed(2))
    t = torch.tensor([250, 500], dtype=torch.long)

    p1 = tiny_bb.predict(x0, t, cond)
    p2 = tiny_bb.predict(x0, t, cond)
    assert torch.equal(p1, p2)

    noisy = tiny_bb.add_noise(x0, eps, t)
    alphas_cumprod = tiny_bb._ddpm_scheduler.alphas_cumprod.to(dtype=x0.dtype)
    a_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
    expected = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * eps
    assert torch.allclose(noisy, expected, atol=1e-6)

    ts = tiny_bb.timesteps(10)
    assert len(ts) == 10

    lat1 = tiny_bb.denoise_to(3, cond[:1] if hasattr(cond, "__getitem__") else tiny_bb.encode(["a photo of a cat"]), seed=5, n_steps=10)
    lat2 = tiny_bb.denoise_to(3, tiny_bb.encode(["a photo of a cat"]), seed=5, n_steps=10)
    assert torch.isfinite(lat1).all()
    assert torch.equal(lat1, lat2)


def test_capture_attention_and_restore(tiny_dir) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig_procs = {k: type(v) for k, v in bb.unet.attn_processors.items()}
    cond = bb.encode(["a photo of a cat"])
    x = torch.randn(1, 4, 8, 8, generator=torch.Generator("cpu").manual_seed(0))
    t = torch.tensor([100], dtype=torch.long)

    with torch.no_grad():
        base_out = bb.predict(x, t, cond)
        with bb.capture_attention() as attn_maps:
            cap_out = bb.predict(x, t, cond)

    assert float((base_out - cap_out).abs().max().item()) <= 1e-5
    ca_count = len(bb.cross_attn_layers())
    assert len(attn_maps) == ca_count
    for name, probs in attn_maps.items():
        assert probs.ndim == 3  # [B, Q, K]
        assert probs.shape[0] == 1 and probs.shape[2] == 77
        row_sums = probs.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), name

    # Processors restored after normal exit
    assert {k: type(v) for k, v in bb.unet.attn_processors.items()} == orig_procs

    # Processors also restored on error
    with pytest.raises(RuntimeError, match="test err"):
        with bb.capture_attention():
            raise RuntimeError("test err")
    assert {k: type(v) for k, v in bb.unet.attn_processors.items()} == orig_procs


def test_sample_determinism(tiny_bb) -> None:
    imgs_a = tiny_bb.sample(["a cat", "a dog"], seeds=[10, 20], steps=2, guidance_scale=3.0, size=16)
    imgs_b = tiny_bb.sample(["a cat", "a dog"], seeds=[10, 20], steps=2, guidance_scale=3.0, size=16)
    imgs_c = tiny_bb.sample(["a cat", "a dog"], seeds=[11, 21], steps=2, guidance_scale=3.0, size=16)

    assert len(imgs_a) == 2
    assert imgs_a[0].size == (16, 16)
    assert np.array_equal(np.array(imgs_a[0]), np.array(imgs_b[0]))
    assert np.array_equal(np.array(imgs_a[1]), np.array(imgs_b[1]))
    assert not np.array_equal(np.array(imgs_a[0]), np.array(imgs_c[0]))

    imgs_batched = tiny_bb.sample(
        ["a cat", "a dog"], seeds=[10, 20], steps=2, guidance_scale=3.0, size=16, batch_size=2
    )
    for u, b in zip(imgs_a, imgs_batched):
        diff = int(np.abs(np.array(u, dtype=np.int16) - np.array(b, dtype=np.int16)).max())
        assert diff <= 2
