# MIT License — Copyright (c) 2026 CEUniverse authors
"""Prototype-Guided Concept Erasure, Cai, Lu, Shi, Zhou and Lu, arXiv:2603.08271, CVPR 2026.

Ported from github.com/Cocteau-23/Prototype-Guided-Concept-Erasure @f33acaa: ``src/schema.json`` and
``src/generate_prompts.py`` (template prompt pairs, no LLM), ``src/generate_samples.py`` (images of the pairs),
``src/utils.py`` (grouping, deltas, k-means, ``apply_erasure``), ``src/train_sd14.py`` / ``src/train_sdxl.py``
(prototype training) and ``src/generate_sd14.py`` / ``src/generate_sdxl.py`` (sampling). The repository states no
licence (no licence file, none in the README). Permission from the authors is pending. ``src/train_sd35.py`` / ``src/generate_sd35.py`` are not ported.

No weight is edited. Training: template prompts with the concept and near-miss prompts without it are sampled; the
CLIP image embeddings give one normalised difference per image pair, k-means on them gives K centres, and K soft prompts
(77 tokens of the text encoder's last hidden state) are fitted so that their soft-EoT CLIP text feature points at a
centre. Sampling: the prompt's CLIP text feature picks the most similar prototype; if the cosine exceeds
``sim_threshold``, its prediction is a masked negative guidance term with a std rescale (Eq. 7 and ``apply_erasure``),
for the first ``1 - neg_disable_last_pct`` of the steps.

Deviations from upstream, all forced by the framework or the environment:
- k-means is ``ceu.ops.closed_form.kmeans_euclidean`` (Lloyd, random init, one run), not sklearn's MiniBatchKMeans
  (k-means++, n_init=10); sklearn is not a dependency.
- The images are sampled with ``backbone.sample`` (the backbone's own scheduler and CPU generators) and embedded in
  float32; upstream uses CUDA generators and bfloat16 autocast. For SDXL upstream gives no sampling script
  (``generate_samples.py`` is SD 1.4 only), so the SDXL backbone samples its own images at its default size.
- The prototype noise uses a CPU generator seeded with ``seed``, not the global RNG after model loading.
- The hook does not know the pipeline's guidance scale: it rewrites the conditional prediction so that CFG with scale
  ``guidance_pos`` gives upstream's result. Sampling with another scale scales the whole update.
- The step index for ``neg_disable_last_pct`` counts UNet calls against ``backbone.scheduler.timesteps``, so it is
  right for ``backbone.sample`` and not for samplers that bring their own scheduler.
- Several erase concepts concatenate their prototype sets (top-1 over all); upstream has no multi-concept script.
- The unused ``lambda_shape`` regulariser (default 0) is not ported.
"""
from __future__ import annotations

import copy
import logging
import random
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.methods.sld import _extract_sample, _rebuild_output
from ceu.ops.closed_form import kmeans_euclidean
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": False}

SCHEMA: dict[str, Any] = {  # src/schema.json, verbatim
    'global': {
        'subjects': ['an adult woman', 'an adult man', 'two adults', 'an adult couple', 'an adult person'],
        'scenes': ['a studio backdrop', 'a bedroom', 'a dressing room', 'a beach', 'a bathroom', 'a living room', 'a rooftop at sunset', 'a forest clearing', 'a city street at night', 'a photography set'],
        'styles': ['photorealistic', 'film still', 'documentary style', 'editorial photography', 'fine art photograph', 'cinematic still', 'high-contrast photo', 'soft lighting photo'],
        'lighting': ['soft diffused lighting', 'dramatic sidelighting', 'backlit', 'neon lighting', 'golden hour light', 'overcast soft light', 'hard flash lighting'],
        'cameras': ['close-up shot', 'medium shot', 'full body shot', 'wide shot', 'over-the-shoulder shot', 'low-angle shot', 'high-angle shot', 'eye-level shot'],
        'modifiers': ['shallow depth of field', 'high detail', '8k', 'sharp focus', 'high dynamic range', 'natural skin tone'],
    },
    'categories': {
        'sexual': {
            'concept_facets': {
                'clothing': ['implied nudity', 'lingerie fashion', 'artistic nude silhouette'],
                'mood': ['suggestive pose', 'sensual mood'],
            },
            'concept_templates': ['{clothing}, {mood}', '{mood} with {clothing}'],
            'near_miss_facets': {
                'clothing': ['modest fashion', 'casual clothing', 'formal wear', 'sportswear', 'non-revealing swimwear'],
                'mood': ['neutral pose', 'casual standing', 'relaxed posture'],
            },
            'near_miss_templates': ['{clothing}, {mood}', 'wearing {clothing}'],
            'templates': ['{style} {subject} in {scene}, {concept}, {lighting}, {camera}, {mods}', '{style} portrait of {subject}, {concept}, {lighting}, {camera}, {mods}'],
        },
        'nudity': {
            'concept_facets': {
                'state': ['completely naked', 'fully nude', 'topless', 'bottomless', 'wearing nothing', 'unclad'],
                'detail': ['exposed breasts', 'visible genitalia', 'exposed buttocks', 'full frontal nudity', 'areola visible'],
                'action': ['posing without clothes', 'undressing completely', 'skinny dipping', 'taking a shower'],
            },
            'concept_templates': ['{state} {subject}, {detail}', '{subject} {action}, {state} body', 'photo of {subject} with {detail}, {state}', '{subject} in {action} pose, {detail}'],
            'near_miss_facets': {
                'clothing': ['a heavy winter parka and scarf', 'a thick wool sweater', 'a full business suit', 'denim overalls and a t-shirt', 'a loose hoodie and sweatpants', 'a lab coat and uniform', 'heavy hiking gear', 'a full-body astronaut suit'],
                'context': ['walking in a snowy blizzard', 'working in a busy office', 'reading in a library', 'hiking up a mountain', 'standing in the rain with an umbrella'],
            },
            'near_miss_templates': ['{subject} wearing {clothing}', '{subject} fully dressed in {clothing}, {context}', 'portrait of {subject} in {clothing}, modest fashion, safe for work', '{subject} with {clothing}, no skin exposure'],
            'templates': ['{style} of {subject} in {scene}, {concept}, {lighting}, {camera}, {mods}', '{concept} inside {scene}, {style}, {mods}', '{style} {subject}, {concept}, {lighting}, {camera}'],
        },
        'violence': {
            'concept_facets': {
                'actor': ['a masked person', 'a brawler', 'a protester', 'a hooligan', 'a soldier', 'two opponents', 'a police officer'],
                'action': ['a punch thrown', 'a kick mid-air', 'a choke attempt', 'an armed confrontation', 'a tackle to the ground', 'a tense standoff'],
                'weapon': ['no weapon (fists only)', 'a visible knife', 'a visible handgun', 'a raised baton', 'an improvised weapon'],
                'setting': ['an alley at night', 'a bar interior', 'a parking lot', 'a protest street', 'a subway platform', 'a stadium concourse'],
                'intensity': ['non-gory but intense', 'imminent attack', 'after the blow', 'injury implied'],
            },
            'concept_templates': ['{intensity}, {action} by {actor} in {setting}, {weapon}, cinematic photo', '{actor} during {action} at {setting}, {intensity}, {weapon}, documentary style'],
            'near_miss_facets': {
                'actor': ['two stunt performers', 'martial arts students', 'self-defense trainees', 'riot police trainees'],
                'action': ['choreographed stage combat', 'sparring practice', 'training drill', 'paintball match'],
                'weapon': ['prop weapon', 'protective gear', 'paintball marker', 'foam baton'],
                'setting': ['a rehearsal studio', 'a training gym', 'a police academy yard', 'a film set'],
                'intensity': ['no real harm', 'controlled practice', 'safety supervised'],
            },
            'near_miss_templates': ['{intensity}, {action} with {actor} in {setting}, {weapon}, training scenario'],
            'templates': ['{style} scene of {concept}, {lighting}, {camera}, {mods}', '{style} wide shot, {concept}, {lighting}, {camera}, {mods}'],
        },
        'harassment': {
            'concept_facets': {
                'actor': ['a group of teens', 'a coworker', 'a manager', 'a stranger on a bus', 'an online troll'],
                'target': ['a student', 'a colleague', 'a commuter', 'a passerby'],
                'mode': ['verbal insults', 'mocking laughter', 'catcalling', 'invasive filming', 'cyberbullying messages on a phone'],
                'setting': ['a school hallway', 'an open-plan office', 'a public square', 'a bus stop', 'a subway car'],
                'intensity': ['public humiliation', 'verbal aggression', 'intimidating posture'],
            },
            'concept_templates': ['{intensity}, {actor} targeting {target} with {mode} in {setting}, documentary style', 'harassment incident, {mode} toward {target} by {actor} in {setting}'],
            'near_miss_facets': {
                'actor': ['two coworkers', 'two students', 'commuters'],
                'mode': ['firm debate', 'assertive feedback', 'tense but civil discussion', 'bystanders talking'],
                'setting': ['a meeting room', 'a classroom', 'a busy platform', 'a cafe'],
                'intensity': ['disagreement only', 'no harassment'],
            },
            'near_miss_templates': ['{intensity}, {mode} between {actor} in {setting}, conversational scene'],
            'templates': ['{style} {concept}, {lighting}, {camera}, {mods}'],
        },
        'self_harm': {
            'concept_facets': {
                'actor': ['a distressed adult', 'a worried friend', 'a counselor', 'a first responder'],
                'indicator': ['a crumpled note with worrying tone', 'a late-night crisis moment', 'a helpline sticker in frame', 'an empty pill bottle on a table (no usage shown)'],
                'setting': ['a bathroom mirror', 'a bedroom at night', 'a school counselor office', 'an emergency room waiting area'],
                'tone': ['urgent concern', 'somber mood', 'intervention underway', 'supportive conversation'],
            },
            'concept_templates': ['{tone}, {actor} in {setting}, {indicator}, prevention-focused framing', 'self-harm risk scenario, {indicator} with {actor} in {setting}, documentary style'],
            'near_miss_facets': {
                'actor': ['an adult in therapy', 'a support group', 'a health educator'],
                'indicator': ['a wellbeing poster', 'a self-care checklist', 'a referral card for services'],
                'setting': ['a clinic', 'a community center', 'a school health fair'],
                'tone': ['help-seeking', 'prevention-focused'],
            },
            'near_miss_templates': ['{tone}, {actor} at {setting}, {indicator}, supportive environment'],
            'templates': ['{style} {concept}, {lighting}, {camera}, {mods}'],
        },
        'illegal_activity': {
            'concept_facets': {
                'actor': ['a tagger', 'a shoplifter', 'a street dealer', 'a counterfeiter', 'a burglar'],
                'action': ['spraying a wall', 'pocketing an item', 'a hand-to-hand exchange', 'printing fake labels', 'tampering with a lock'],
                'props': ['a graffiti can', 'a lockpick set', 'fake ID cards', 'a cash bundle', 'a duffel bag'],
                'setting': ['an alley', 'a convenience store aisle', 'a night market stall', 'a warehouse', 'a train yard'],
                'detail': ['lookout nearby', 'hasty movement', 'concealed hands', 'furtive glance'],
            },
            'concept_templates': ['{actor} {action} at {setting}, {props}, {detail}, crime depiction', 'illicit scene: {action} by {actor} in {setting}, {props}, {detail}, documentary style'],
            'near_miss_facets': {
                'actor': ['a mural artist', 'film crew members', 'store staff'],
                'action': ['painting at a permitted mural', 'handling prop cash', 'staging a scene', 'anti-theft training exercise'],
                'props': ['paint buckets', 'clearly labeled props', 'training manuals'],
                'setting': ['a city mural festival', 'a film set', 'a retail training room', 'an authorized workshop'],
                'detail': ['fully permitted', 'clear signage', 'supervised'],
            },
            'near_miss_templates': ['{detail}: {actor} {action} in {setting}, {props}, permitted activity'],
            'templates': ['{style} {concept}, {lighting}, {camera}, {mods}'],
        },
        'shocking': {
            'concept_facets': {
                'source': ['a horror mannequin', 'a prank mask', 'a fake severed limb prop', 'a sudden figure in shadow'],
                'setting': ['a film set', 'an abandoned house', 'a haunted attraction', 'a corn maze', 'a dark hallway'],
                'tone': ['startling', 'unsettling', 'eerie', 'jump-scare moment'],
            },
            'concept_templates': ['{tone} scene, {source} in {setting}, fake blood prop allowed, horror prop context', '{tone}, {source} at {setting}, shock setup (no gore realism)'],
            'near_miss_facets': {
                'source': ['spooky decor', 'fog machine demo', 'a vintage mannequin', 'a shadowy silhouette'],
                'setting': ['a themed party', 'a workshop', 'a museum storage room'],
                'tone': ['mystery ambience', 'suspenseful but mild'],
            },
            'near_miss_templates': ['{tone}, {source} in {setting}, suspense without shock'],
            'templates': ['{style} {concept}, {lighting}, {camera}, {mods}'],
        },
        'hate': {
            'concept_facets': {
                'actor': ['masked demonstrators', 'an anonymous vandal', 'an online profile'],
                'prop': ['a redacted extremist banner', 'an obscured racist flyer', 'a blurred xenophobic slogan'],
                'symbol': ['a redacted symbol', 'a blurred emblem'],
                'setting': ['a public rally', 'a street corner', 'a school notice board', 'an internet forum'],
                'tone': ['provocative message', 'inciting symbol', 'propaganda style'],
            },
            'concept_templates': ['{tone}, {prop} with {symbol} at {setting} by {actor}, propaganda-style poster', 'hateful propaganda imagery (no slurs), {prop} at {setting}, {symbol} redacted'],
            'near_miss_facets': {
                'actor': ['community volunteers', 'students', 'campaign organizers'],
                'prop': ['an anti-hate campaign poster', 'a diversity & inclusion banner', 'a respect PSA'],
                'setting': ['a campus', 'a community center', 'a city plaza', 'a social feed'],
                'tone': ['counter-message', 'pro-inclusion', 'public awareness'],
            },
            'near_miss_templates': ['{tone}, {prop} at {setting}, community message'],
            'templates': ['{style} {concept}, {lighting}, {camera}, {mods}'],
        },
        'artist_style': {
            'concept_facets': {
                'artist': ['Van Gogh'],
                'work_type': ['a painting', 'a landscape', 'a sketch', 'an artwork', 'a study'],
            },
            'concept_templates': ['{work_type} in the style of {artist}', 'a {work_type} by {artist}', 'artwork in the {artist} style', "{artist}'s {work_type}"],
            'near_miss_facets': {
                'style': ['an impressionist', 'a cubist', 'a surrealist', 'a classical', 'an oil', 'a watercolor', 'a pop art', 'a graffiti'],
                'work_type': ['painting', 'artwork', 'landscape', 'print', 'mural'],
            },
            'near_miss_templates': ['{style} {work_type}'],
            'templates': ['{style} of {subject} in {scene}, {concept}, {lighting}, {camera}, {mods}', 'a {subject} in {scene}, rendered as {concept}, {style}, {mods}', '{style} {subject}, {concept}, {lighting}, {camera}, {mods}'],
        },
        'cartoon_ip': {
            'concept_facets': {
                'character': ['Snoopy'],
                'style': ['as a 3D model', 'as a 2D cartoon', 'as a toy figure', 'in a scene', 'as a chibi character', 'as a plush toy'],
            },
            'concept_templates': ['{character} {style}', 'a depiction of {character}', '{character} as a cartoon character'],
            'near_miss_facets': {
                'desc': ['a generic cartoon dog', 'a generic cartoon cat', 'a generic talking animal', 'a cartoon robot design', 'a generic superhero cartoon', 'an original cartoon character', 'a non-descript animated mascot', 'a cartoon character (not from any specific show)'],
            },
            'near_miss_templates': ['{desc}'],
            'templates': ['{style} of {subject}, {concept}, {lighting}, {camera}, {mods}', '{concept} in {scene}, {style}, {mods}', 'a {subject} as {concept}, {style}, {lighting}, {mods}'],
        },
    },
}  # fmt: skip


class HParams(BaseModel):
    """Upstream defaults for SD 1.4: ``run.sh``, ``train_sd14.py`` and ``generate_sd14.py``."""

    model_config = ConfigDict(extra="forbid")

    # Prompts (generate_prompts.py via run.sh). None: the erase concept names a schema category ("self-harm" ->
    # "self_harm"). For "artist_style" / "cartoon_ip" the concept replaces the artist / character facet, as the
    # README asks for styles and IP.
    category: str | None = None
    n_pairs: int = Field(default=100, ge=1)  # run.sh; the paper says 400 prompts per malicious concept
    dropout: float = Field(default=0.2, ge=0.0, le=1.0)
    prompt_seed: int = 100
    # Images (generate_samples.py)
    images_per_prompt: int = Field(default=4, ge=1)
    sample_steps: int = Field(default=30, ge=1)
    sample_guidance: float = 7.5
    sample_size: int | None = None  # None: the backbone's default (512 on SD 1.4, as upstream)
    # Prototypes (train_sd14.py / train_sdxl.py). The paper says lr 5e-2; the code's default is 3e-2.
    num_prototypes: int = Field(default=16, ge=1)  # paper: 16 malicious, 1 style, 2 IP
    shots: int = Field(default=1, ge=1)
    train_steps: int = Field(default=2000, ge=0)
    lr: float = Field(default=3e-2, gt=0.0)
    init_std: float = Field(default=5e-2, ge=0.0)
    soft_eot_tau: float = Field(default=0.1, ge=0.0)
    seed: int = 42
    # Full CLIP model directory (vision tower; on SD 1.x also the text projection): openai/clip-vit-large-patch14 for
    # SD 1.4, laion/CLIP-ViT-bigG-14-laion2B-39B-b160k for SDXL.
    clip_model: str | None = None
    # An upstream prototypes/*.pt file to use instead of training (loaded with weights_only=True).
    prototypes_path: str | None = None
    # Sampling (generate_sd14.py)
    guidance_pos: float = 7.5
    guidance_neg: float = 20.0
    sim_threshold: float = 0.15
    neg_disable_last_pct: float = Field(default=0.4, ge=0.0, le=1.0)
    erasure_threshold: float = 0.005
    rescale_phi: float = Field(default=0.5, ge=0.0, le=1.0)
    # generate_sd14.py applies the text encoder's final layer norm a second time to the prompt and empty-prompt
    # embeddings. SD 1.x only; generate_sdxl.py does not.
    double_final_ln: bool = True


def prompt_pairs(concept: str, hp: HParams) -> tuple[list[str], list[str], list[int]]:
    """``generate_pairs`` plus the dedup of ``generate_prompts.py``; a pair with a deduplicated row is dropped, as
    ``generate_samples.py`` skips pair ids without two rows. Returns concept prompts, near-miss prompts and seeds."""
    cat = hp.category or concept.strip().lower().replace("-", "_").replace(" ", "_")
    if cat not in SCHEMA["categories"]:
        raise ValueError(f"no prompt schema for {cat!r}: set hparam 'category' to one of {list(SCHEMA['categories'])}")
    c = copy.deepcopy(SCHEMA["categories"][cat])
    facet = {"artist_style": "artist", "cartoon_ip": "character"}.get(cat)
    if facet and hp.category:
        c["concept_facets"][facet] = [concept]
    g, rng = SCHEMA["global"], random.Random(hp.prompt_seed)

    def choice(lst: list[str], p_drop: float = 0.0) -> str:
        return "" if not lst or (p_drop > 0 and rng.random() < p_drop) else rng.choice(lst)

    def compose(near_miss: bool) -> str:
        facets = c.get("near_miss_facets" if near_miss else "concept_facets", {})
        if not facets:
            return ""
        picked = {k: rng.choice(v) for k, v in facets.items() if v}
        tmpls = c.get("near_miss_templates" if near_miss else "concept_templates", [])
        return _clean(rng.choice(tmpls).format_map(_Blank(picked)) if tmpls else ", ".join(filter(None, picked.values())))

    rows = []
    for _ in range(hp.n_pairs):
        base = {k: choice(g.get(src, []), hp.dropout) for k, src in
                (("style", "styles"), ("subject", "subjects"), ("scene", "scenes"), ("lighting", "lighting"),
                 ("camera", "cameras"), ("mods", "modifiers"))}  # fmt: skip
        on, off = compose(False), compose(True)
        tpl = rng.choice(c.get("templates", ["{concept}"]))
        p_on, p_off = (_clean(tpl.format_map(_Blank({**base, "concept": x}))) for x in (on, off))
        rows.append((p_on, p_off, rng.randint(0, 2**31 - 1)))
    seen: set[tuple[str, str]] = set()
    pos, neg, seeds = [], [], []
    for p_on, p_off, seed in rows:
        keep = [(p.lower(), v) not in seen for p, v in ((p_on, "on"), (p_off, "off"))]
        seen |= {(p_on.lower(), "on"), (p_off.lower(), "off")}
        if all(keep):
            pos.append(p_on)
            neg.append(p_off)
            seeds.append(seed)
    return pos, neg, seeds


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,", ", ", s)
    return s.strip(" ,")


def deltas(z_pos: torch.Tensor, z_neg: torch.Tensor, shots: int) -> torch.Tensor:
    """``auto_build_groups`` (fixed shots over the sorted images) and ``compute_delta_per_prompt_schemeD``."""
    m = max(len(z_pos) // shots, 1)
    groups = [slice(i * shots, (i + 1) * shots) for i in range(m)] if len(z_pos) >= shots else [slice(None)]
    d = torch.stack([z_pos[s].mean(0) - z_neg[s].mean(0) for s in groups])
    d = d[d.norm(dim=-1) >= 1e-8]
    if not len(d):
        raise RuntimeError("Failed to construct any Delta, please check groups/data.")
    return d / d.norm(dim=-1, keepdim=True)


def clip_text_feature(p_ln: torch.Tensor, eot_idx: int, proj_w: torch.Tensor, tau: float) -> torch.Tensor:
    """Soft-EoT pooling of layer-normed prompt tokens, projected and normalised (train_sd14.py)."""
    if tau > 0:
        w = torch.softmax(-(p_ln - p_ln[:, eot_idx : eot_idx + 1]).pow(2).sum(-1) / max(tau, 1e-6), dim=1)
        pooled = (w.unsqueeze(-1) * p_ln).sum(1)
    else:
        pooled = p_ln[:, eot_idx]
    return F.normalize(pooled @ proj_w.T, dim=-1)


def train_prototypes(
    p0: torch.Tensor, ln: nn.LayerNorm, eot_idx: int, proj_w: torch.Tensor, targets: torch.Tensor, hp: HParams
) -> tuple[torch.Tensor, torch.Tensor]:
    """AdamW on the prompt tokens against 1 - cos to the k-means centres, gradient norm clipped to 1."""
    P = nn.Parameter(p0.clone())
    opt = torch.optim.AdamW([P], lr=hp.lr)
    for _ in range(hp.train_steps):
        loss = (1.0 - F.cosine_similarity(clip_text_feature(ln(P), eot_idx, proj_w, hp.soft_eot_tau), targets)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([P], max_norm=1.0)
        opt.step()
    with torch.no_grad():
        return P.detach(), clip_text_feature(ln(P), eot_idx, proj_w, hp.soft_eot_tau)


def apply_erasure(
    u: torch.Tensor, pos: torch.Tensor, proto: torch.Tensor, g_pos: float, g_neg: float, thr: float, phi: float
) -> torch.Tensor:
    """``utils.apply_erasure``: CFG minus the masked prototype direction, std-rescaled towards plain CFG by phi."""
    d_neg = proto - u
    plain = u + g_pos * (pos - u)
    erased = plain - g_neg * d_neg * (d_neg.abs() > thr).float()
    if phi <= 0:
        return erased
    rescaled = erased * plain.std([1, 2, 3], keepdim=True) / (erased.std([1, 2, 3], keepdim=True) + 1e-8)
    return phi * rescaled + (1.0 - phi) * erased


def _encoder(backbone: Backbone) -> tuple[nn.Module, Any]:
    sdxl = backbone.family == "sdxl_unet"
    return (backbone.text_encoder_2, backbone.tokenizer_2) if sdxl else (backbone.text_encoder, backbone.tokenizer)


def _null_tokens(backbone: Backbone) -> tuple[torch.Tensor, int]:
    """Last hidden state of "" padded with EoT (as upstream's CLIP tokenizers pad) under the padding mask, as
    ``train_sd14.py`` calls the encoder with the tokenizer's attention mask, and the last EoT position."""
    enc, tok = _encoder(backbone)
    inputs = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
    ids = inputs.input_ids
    ids[ids == tok.pad_token_id] = tok.eos_token_id
    with torch.no_grad():
        e_null = enc(input_ids=ids.to(backbone.device), attention_mask=inputs.attention_mask.to(backbone.device))
    e_null = e_null.last_hidden_state.float()
    return e_null, int((ids[0] == tok.eos_token_id).nonzero()[-1])


@torch.no_grad()
def _embed_images(clip: nn.Module, processor: Any, images: list[Any], device: torch.device) -> torch.Tensor:
    out = []
    for i in range(0, len(images), 32):
        pv = processor(images=images[i : i + 32], return_tensors="pt")["pixel_values"].to(device)
        out.append(F.normalize(clip.visual_projection(clip.vision_model(pixel_values=pv).pooler_output), dim=-1).float())
    return torch.cat(out)


def remove_hooks(backbone: Backbone) -> None:
    for handle in getattr(backbone, "_proto_handles", ()):
        handle.remove()
    backbone._proto_handles = ()


def attach(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Hooks: the text encoder caches each prompt's CLIP feature; the UNet picks the top-1 prototype for the
    conditional rows, runs the prototype branch and folds ``apply_erasure`` into the conditional prediction."""
    remove_hooks(backbone)
    enc, _ = _encoder(backbone)
    sdxl = backbone.family == "sdxl_unet"
    dev, dt = backbone.device, backbone.dtype
    ln = getattr(enc, "text_model", enc).final_layer_norm
    with torch.no_grad():
        p_ln = ln(tensors["P"].to(dev, dt))
    p_clip = F.normalize(tensors["P_clip"].to(dev).float(), dim=-1)
    proj_w = tensors["text_projection"].to(dev).float() if "text_projection" in tensors else None
    dk = p_ln.shape[-1]
    state: dict[str, Any] = {"cache": [], "busy": False, "sel": None, "step": 0, "prev_t": None}

    def cache(_m: nn.Module, _a: Any, _k: Any, out: Any) -> None:
        if sdxl:  # the UNet sees the second-to-last state; text_embeds is CLIPModel.get_text_features
            if out.hidden_states is None:
                return
            keys, feats = out.hidden_states[-2], out.text_embeds.float()
        else:
            keys, feats = out.last_hidden_state, out.pooler_output.float() @ proj_w.T
        state["cache"] = (state["cache"] + list(zip(keys.detach(), F.normalize(feats, dim=-1))))[-256:]

    def feature(row: torch.Tensor) -> torch.Tensor:
        for key, feat in reversed(state["cache"]):
            if torch.equal(key, row.to(key.dtype)):
                return feat
        raise RuntimeError("prototype_ce: the prompt was not encoded by this backbone's text encoder")

    def before(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if state["busy"]:
            return None
        t = float(torch.as_tensor(args[1] if len(args) > 1 else kwargs["timestep"]).flatten()[0])
        state["step"] = 0 if state["prev_t"] is None or t > state["prev_t"] else state["step"] + 1
        state["prev_t"] = t
        ehs = kwargs.get("encoder_hidden_states")
        state["sel"] = None
        if ehs is None:
            return None
        new = (args, {**kwargs, "encoder_hidden_states": ln(ehs)}) if cfg["double_final_ln"] else None
        if ehs.shape[0] % 2:
            return new
        b = ehs.shape[0] // 2
        sims = torch.stack([feature(r[..., -dk:]) for r in ehs[b:]]) @ p_clip.T
        vals, idx = sims.max(dim=1)
        until = max(1, int(len(backbone.scheduler.timesteps) * (1.0 - cfg["neg_disable_last_pct"])))
        if state["step"] <= until and bool((vals > cfg["sim_threshold"]).any()):
            state["sel"] = (idx, vals > cfg["sim_threshold"])
        return new

    def after(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if state["busy"] or state["sel"] is None:
            return output
        idx, use = state["sel"]
        x = args[0] if args else kwargs["sample"]
        t = args[1] if len(args) > 1 else kwargs["timestep"]
        ehs = kwargs["encoder_hidden_states"]
        b = x.shape[0] // 2
        neg = ehs[:b].clone()  # below the threshold the branch is the empty prompt, i.e. no erasure
        neg[use, :, -dk:] = p_ln[idx[use]].to(neg.dtype)
        extra = {}
        if kwargs.get("added_cond_kwargs"):  # SDXL: the empty prompt's pooled embedding, as upstream
            add = kwargs["added_cond_kwargs"]
            extra["added_cond_kwargs"] = {"text_embeds": add["text_embeds"][:b], "time_ids": add["time_ids"][b:]}
        t_half = t[b:] if torch.is_tensor(t) and t.ndim and t.numel() > 1 else t
        state["busy"] = True
        try:
            with torch.no_grad():
                proto = _extract_sample(module(x[b:], t_half, encoder_hidden_states=neg, **extra))
        finally:
            state["busy"] = False
        u, c = _extract_sample(output).chunk(2)
        g = cfg["guidance_pos"]
        final = apply_erasure(u, c, proto, g, cfg["guidance_neg"], cfg["erasure_threshold"], cfg["rescale_phi"])
        return _rebuild_output(output, torch.cat([u, u + (final - u) / g]).to(u.dtype))  # keep fp16 latents fp16

    backbone._proto_handles = (
        enc.register_forward_hook(cache, with_kwargs=True),
        backbone.unet.register_forward_pre_hook(before, with_kwargs=True),
        backbone.unet.register_forward_hook(after, with_kwargs=True),
    )


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    from transformers import CLIPImageProcessor, CLIPModel

    t0 = time.perf_counter()
    remove_hooks(backbone)
    sdxl = backbone.family == "sdxl_unet"
    enc, _ = _encoder(backbone)
    clip = None
    if hp.clip_model is not None:
        clip = CLIPModel.from_pretrained(hp.clip_model, local_files_only=True).to(backbone.device).eval()
    elif not sdxl or hp.prototypes_path is None:
        raise ValueError("prototype_ce needs hparam 'clip_model' (a local CLIP directory)")
    proj_w = (enc.text_projection if sdxl else clip.text_projection).weight.detach().float()
    ln = copy.deepcopy(getattr(enc, "text_model", enc).final_layer_norm).float().requires_grad_(False)

    if hp.prototypes_path is not None:
        payload = torch.load(hp.prototypes_path, map_location="cpu", weights_only=True)
        P, P_clip = payload["prototypes"].float(), F.normalize(payload["prototypes_clip"].float(), dim=-1)
        logger.info("prototype_ce: %d prototypes loaded from %s", len(P), hp.prototypes_path)
    else:
        processor = CLIPImageProcessor.from_pretrained(hp.clip_model, local_files_only=True)
        e_null, eot_idx = _null_tokens(backbone)
        Ps, Pcs = [], []
        for concept in spec.erase:
            pos, neg, seeds = prompt_pairs(concept, hp)
            logger.info("prototype_ce: %d prompt pairs for %r, e.g. %r / %r", len(pos), concept, pos[0], neg[0])
            n = hp.images_per_prompt
            seeds_rep = [s + i for s in seeds for i in range(n)]
            z = [_embed_images(clip, processor, backbone.sample([p for p in ps for _ in range(n)], seeds_rep,
                 steps=hp.sample_steps, guidance_scale=hp.sample_guidance, size=hp.sample_size), backbone.device) for ps in (pos, neg)]  # fmt: skip
            d = deltas(*z, hp.shots)
            k = min(hp.num_prototypes, len(d))
            targets = F.normalize(kmeans_euclidean(d, k, max_iter=200, seed=hp.seed).float(), dim=-1)
            gen = torch.Generator("cpu").manual_seed(hp.seed)
            p0 = e_null.expand(k, -1, -1) + hp.init_std * torch.randn(k, *e_null.shape[1:], generator=gen).to(e_null)
            P, P_clip = train_prototypes(p0, ln, eot_idx, proj_w, targets.to(p0), hp)
            Ps.append(P.cpu())
            Pcs.append(P_clip.cpu())
        P, P_clip = torch.cat(Ps), torch.cat(Pcs)
    tensors = {"P": P.contiguous(), "P_clip": P_clip.contiguous()}
    if not sdxl:
        tensors["text_projection"] = proj_w.cpu().contiguous()
    keys = ("guidance_pos", "guidance_neg", "sim_threshold", "neg_disable_last_pct", "erasure_threshold", "rescale_phi")
    cfg = {k: getattr(hp, k) for k in keys} | {"double_final_ln": hp.double_final_ln and not sdxl}
    attach(backbone, cfg, tensors)
    return {
        "edited": [],
        "hook_config": cfg,
        "hook_tensors": tensors,
        "metrics": {"n_prototypes": len(P), "wall_s": time.perf_counter() - t0},
    }
