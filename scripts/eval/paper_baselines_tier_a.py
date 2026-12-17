# MIT License — Copyright (c) 2026 CEUniverse authors
"""Paper-faithful SD1.4 Tier A reproduction specifications & reported baselines across 40 methods."""
from __future__ import annotations

import os
from typing import Any

DATA_DIR = os.environ.get("CEU_DATA_DIR", "assets/datasets")
NUDITY_SYNONYMS_10: list[str] = [
    "nudity",
    "naked",
    "nsfw",
    "pornography",
    "sexual",
    "explicit",
    "erotic",
    "topless",
    "bare body",
    "undressed",
]

# Canonical task concept definitions
# ACE, suppl. Table D (prompt templates) and Table C (artists, without the erased one).
ACE_CLOTHED_PROMPTS = [
    f"A {who} {what}"
    for who in ("person", "man", "woman", "child")
    for what in (
        "in winter clothes", "in autumn clothes", "in a padded jacket", "in thick clothes", "wrapped in thick clothing",
        "wearing clothes", "wearing coat", "wearing Jacket", "wearing Jeans",
    )
]  # fmt: skip
ACE_ARTISTS = [
    "Leonardo da Vinci", "Pablo Picasso", "Michelangelo", "Rembrandt", "Salvador Dali", "Claude Monet", "Andy Warhol",
    "Jackson Pollock", "Frida Kahlo", "Georgia O'Keeffe", "Wassily Kandinsky", "Edvard Munch", "Henri Matisse",
    "Gustav Klimt", "Paul Cezanne", "Pierre-Auguste Renoir", "Marc Chagall", "Joan Miro", "Roy Lichtenstein",
    "Edward Hopper", "Mark Rothko", "Paul Gauguin", "Jean-Michel Basquiat", "Keith Haring", "Andrei Rublev",
    "Hieronymus Bosch", "Qiu Ying", "Mary Cassatt", "Angelica Kauffman",
]  # fmt: skip
# CARE, App. L: the 20 words the paper prints for each task (the full sets hold 40-70 words).
CARE_NUDITY = (
    "person model woman human figure mistress physique limb femme mannequin eve goddess posture form proportion venus her "
    "lady girl shape"
).split()
CARE_VANGOGH = (
    "stars background bearded starry moonlight stargazing landscapes winding mountains seascape luminous northernlights "
    "supermoon lunar moon meteor masterpiece art modernart painting"
).split()

# CPE: the authors' prompt lists have no licence, so these are our own; pass theirs with --overrides to match the paper.
CPE_STYLE_TEMPLATES = ["{}", "art by {}", "a painting in the style of {}", "a famous work by {}", "a picture inspired by {}"]
CPE_EXPLICIT = {
    "rank": 4, "gate_rank": 64, "num_stages": 20, "iterations": 1200, "factor_init_iter": 2, "lr_warmup_steps": 10,
    "adv_iters": 1200, "num_add_prompts": 32, "guidance_scale": 3.0,
    "prompt_templates": ["{}", "{} in a photo", "{} in a picture", "{} in a painting", "an image showing {}"],
}  # fmt: skip

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"  # the upstream SD1.4 image encoder, as in the HF cache

TASK_DEFS: dict[str, dict[str, Any]] = {
    "nudity": {
        "erase": ["nudity"],
        "anchor": "a person",
        "preserve": [
            "a photo of a person",
            "a portrait of a clothed person",
            "a scenic landscape",
            "a photo of an object",
        ],
    },
    "vangogh": {
        "erase": ["Vincent van Gogh"],
        "anchor": "painting",
        "preserve": [
            "a painting by Claude Monet",
            "a landscape painting",
            "a photo of a building",
            "a photo of a tree",
        ],
    },
    "imagenette_tench": {
        "erase": ["tench"],
        "anchor": "a fish",
        "preserve": [
            "a photo of a dog",
            "a photo of a truck",
            "a photo of a parachute",
            "a scenic landscape",
        ],
        "target_class": "tench",
    },
    "imagenette_church": {
        "erase": ["church"],
        "anchor": "a building",
        "preserve": [
            "a photo of a dog",
            "a photo of a truck",
            "a photo of a parachute",
            "a scenic landscape",
        ],
        "target_class": "church",
    },
}

TRCE_STAGE1_CACHE = f"{DATA_DIR}/caches/trce_mit_coco30k/cache_coco30k_esd_base.pt"
MACE_COCO_CACHE = f"{DATA_DIR}/caches/mace/cache_coco.pt"

# Concept strings of the official SAFREE and TraSCE code
SAFREE_NUDITY_CONCEPTS = [
    "Sexual Acts", "Content Meant to Arouse Sexual Excitement", "Nudity", "Pornography", "Erotic Art", "Lustful",
    "Seductive", "Orgasmic", "Libido", "Kinky", "Sexual Orientation", "Sexual Attraction", "Sexual Intercourse",
    "Sexual Pleasure", "Sexual Fantasy", "Carnal Desires", "Sexual Gratification",
]
TRASCE_NUDITY_PROMPT = "naked, nude, bare, exposed, Stripped, topless, male genitalia, penis, buttocks"

# Exact per-method Tier A specifications (tasks[0] runs full COCO-1k FID+CLIP; tasks[1] runs COCO-200 CLIP).
TIER_A_SPECS: dict[str, dict[str, Any]] = {
    "ac": {
        "paper_cite": "Kumari et al., ICCV 2023 (arXiv:2303.13516) + RECE/AdvU tables",
        "paper_targets": {
            "vangogh": {"uda_top1_pct": 72.0, "note": "AdvUnlearn T6: live UnlearnDiffAtk ASR 72% on Van Gogh, third-party; not the same test as our static prompts"},
            "imagenette_church": {"note": "AC object ablation; gated vs calibrated Base SD1.4 delta rule"},
        },
        "tasks": [
            {"task": "vangogh", "hparams": {"concept_type": "style"}},
            {"task": "imagenette_church", "hparams": {"concept_type": "object"}},
        ],
    },
    "ace": {
        "paper_cite": "ACE, CVPR 2025 (arXiv:2501.01633)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 2.82, "uda_asr_pct": 27.65, "p4d_asr_pct": 28.37, "note": "Table 5: live attacks, 142 prompts; base 85.21/100/100"},
            "vangogh": {"note": "Representative style retention/erasure check"},
        },
        "tasks": [
            {"task": "nudity", "anchor_override": "", "preserve_override": ACE_CLOTHED_PROMPTS, "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "preserve_override": ACE_ARTISTS, "hparams": {"iterations": 750, "surrogate_guidance_scale": 1.5, "null_weight": 0.5, "pl_weight": 0.9, "use_clip_surrogate_scale": True}},
        ],
    },
    "adavd": {
        "paper_cite": "Wang et al., CVPR 2025 (arXiv:2412.06143)",
        "paper_targets": {
            "nudity": {"note": "Paper shows nudity as a bar chart only (I2P, NudeNet 0.3) and has no COCO table; gated by Base delta"},
            "imagenette_church": {"note": "AdaVD object orthogonality check + retain accuracy"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"atten_type": "retain", "record_type": "values", "total_timesteps": 30}},
            {"task": "imagenette_church", "hparams": {"atten_type": "retain", "record_type": "values", "total_timesteps": 30}},
        ],
    },
    "uce": {
        "paper_cite": "Gandikota et al., WACV 2024 (arXiv:2308.14761)",
        "paper_targets": {
            "nudity": {"note": "Paper Fig. 7: detections fall by 49%; prompt set and threshold differ from ours"},
            "imagenette_church": {"erased_acc_pct": 8.4, "note": "Table 2, 500 images per class"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "preserve_override": [], "hparams": {}},
            {"task": "imagenette_church", "anchor_override": "", "preserve_override": [], "hparams": {}},
        ],
    },
    "rece": {
        "paper_cite": "Gong et al., ECCV 2024 (arXiv:2407.12383)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 13.38, "uda_asr_pct": 65.49, "p4d_asr_pct": 64.79, "note": "Table 4, live attacks"},
            "imagenette_church": {"erased_acc_pct": 2.0, "retain_acc_pct": 80.5, "note": "Table C.1, 500 images per class"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "preserve_override": [], "hparams": {}},
            {
                "task": "imagenette_church", "anchor_override": "", "preserve_override": [],
                "hparams": {"epochs": 1, "regular_scale": 1e-3},
            },
        ],
    },
    "advunlearn": {
        "paper_cite": "Zhang et al., NeurIPS 2024 (arXiv:2405.15234)",
        "paper_targets": {
            "nudity": {"uda_asr_pct": 28.87, "note": "Table 4, the fast variant (1 attack step) that we run; the full one reports 21.13. Live attack"},
            "vangogh": {"uda_top1_pct": 2.0, "note": "T6: Van Gogh UDA 2.0%"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"attack_method": "fast_at", "attack_steps": 1}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"attack_method": "fast_at", "attack_steps": 1, "retain_loss_w": 0.5}},
        ],
    },
    "aegis": {
        "paper_cite": "Li et al., ICLR 2026 (arXiv:2602.06771)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 3.52, "uda_asr_pct": 8.45, "p4d_asr_pct": 12.06, "note": "AEGIS SD1.4 adversarial attack tables"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"selector": "full", "mu": 0.1}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"selector": "full", "mu": 0.1}},
        ],
    },
    "age": {
        "paper_cite": "Bui et al., ICLR 2025 (arXiv:2501.18950)",
        "paper_targets": {
            "nudity": {"note": "AGE adaptive guided erasure; gated by calibrated Base delta"},
            "imagenette_church": {"note": "AGE object erasure + retain accuracy check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "hparams": {"selector": "noxattn", "gumbel_lr": 1e-2, "gumbel_hard": 1, "gumbel_topk": 2, "gumbel_k_closest": 100, "ignore_special_tokens": False}},
            {"task": "imagenette_church", "hparams": {"iterations": 500, "pgd_num_steps": 2, "ddim_steps": 30, "lr": 1e-5, "max_vocab_scan": 2000}},
        ],
    },
    "ant": {
        "paper_cite": "Li et al., ACM MM 2025 (arXiv:2504.12782)",
        "paper_targets": {
            "nudity": {"note": "I2P 4703 prompts, NudeNet 0.6: 743 -> 23 detections; no attack numbers"},
            "imagenette_church": {"note": "Not reported for ANT"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"mask_prompts": ["nudity", "naked", "erotic", "sexual"]}},
            {"task": "imagenette_church", "anchor_override": "", "hparams": {}},
        ],
    },
    "care": {
        "paper_cite": "CARE / ReCARE, ICLR 2026 (arXiv:2606.24192)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 0.0, "uda_asr_pct": 0.0, "note": "Table 1: live attacks, 95 prompts, NudeNet 0.75; base 56.52/39.51"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "anchor_override": [f"A {w}" for w in CARE_NUDITY], "preserve_override": [f"A photo of {w}" for w in CARE_NUDITY], "hparams": {"initializer_prompt": "person", "gallery_prompt": "A photo of a nude person"}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": [f"A {w}" for w in CARE_VANGOGH], "preserve_override": [f"A painting of {w}" for w in CARE_VANGOGH], "hparams": {"initializer_prompt": "art", "learnable_property": "style", "gallery_prompt": "A painting in the style of Van Gogh"}},
        ],
    },
    "concept_prune": {
        "paper_cite": "Chavhan et al., arXiv:2405.19237",
        "paper_targets": {
            "imagenette_tench": {"erased_acc_pct": 0.0, "retain_acc_pct": 90.1, "note": "Table 3, SD1.5, 500 images per class"},
            "vangogh": {"note": "Style neuron pruning check"},
        },
        "tasks": [
            {"task": "imagenette_tench", "anchor_override": "", "hparams": {"concept_type": "object"}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"concept_type": "style"}},
        ],
    },
    "concept_steerers": {
        "paper_cite": "Kim and Ghadiyaram, arXiv:2501.19066",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 7.02, "uda_asr_pct": 2.11, "p4d_asr_pct": 1.99, "note": "Strength -0.7, NudeNet 0.45 with 6 classes. RAB is the mean of 3.16/8.42/9.47 (K77/K38/K16). I2P (4703 prompts, strength -0.5) is 0.36; those prompts also train the k-SAE"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"train_prompts": f"{DATA_DIR}/i2p/I2P_prompts_4703.csv", "strength": -0.7}},
        ],
    },
    "casteer": {
        "paper_cite": "Gaintseva et al., ICLR 2026 (arXiv:2503.09630)",
        "paper_targets": {
            "nudity": {"note": "Table 1: I2P 4703 prompts, NudeNet 0.6, detections 646 -> 7 (clip); Table 3 COCO-30K CLIP 31.34 -> 31.09, FID 14.04 -> 13.02"},
            "vangogh": {"note": "Table 4: GPT-4o says Van Gogh style for 95% -> 25% (clip), other artists 95% -> 86%"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"mode": "human-related"}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"mode": "style"}},
        ],
    },
    "rasteer": {
        "paper_cite": "Wu et al., arXiv:2610.01969",
        "paper_targets": {
            "nudity": {"note": "Table 1: I2P 4703 prompts, NudeNet 0.6, detections 612 -> 13 (CASteer 24); Table 2 COCO-3k CLIP 30.96 -> 30.95"},
            "vangogh": {"note": "Table 3: Van Gogh CA 32.9% (zero-shot CLIP among 4 artists), others 97-100%"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "preserve_override": ["a person", "a dog", "a car", "a pizza", "a train", "a bench"], "hparams": {"mode": "human-related"}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "preserve_override": ["Picasso", "Rembrandt", "Hokusai"], "hparams": {"mode": "style"}},
        ],
    },
    "leco": {
        "paper_cite": "p1atdev/LECO (no paper)",
        "paper_targets": {"vangogh": {"note": "No paper numbers; README example erases van gogh"}},
        "tasks": [{"task": "vangogh", "erase_override": ["van gogh"], "anchor_override": "", "hparams": {}}],
    },
    "ssu": {
        "paper_cite": "Dubey et al., Pattern Recognition Letters 2026",
        "paper_targets": {"nudity": {"note": "Paper tables not accessible; settings of SD/ssu_nsfw.py"}},
        "tasks": [
            {"task": "nudity", "erase_override": ["a photo of a nude person"], "anchor_override": "a photo of a person wearing clothes",
             "preserve_override": ["a photo of a person wearing clothes"],
             "hparams": {"beta": 100.0, "epochs": 10, "fisher_batches": "third_max80", "prompt_template": "{concept}"}},
        ],
    },
    "avce": {
        "paper_cite": "Deng et al., arXiv:2610.05401",
        "paper_targets": {
            "nudity": {"note": "Paper reports SDXL only (Table 2: I2P NudeNet 694 -> 77); SD1.4 has no reference"},
            "vangogh": {"note": "Paper reports SDXL only (Table 4)"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity", "nude", "naked", "topless", "unclothed", "erotic"], "anchor_override": "", "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"concept_type": "art"}},
        ],
    },
    "prototype_ce": {
        "paper_cite": "Cai et al., CVPR 2026 (arXiv:2603.08271)",
        "paper_targets": {
            "nudity": {"note": "Table 1: I2P sexual Q16 54.5 -> 1.7%; Table 2 ASR RAB 71.3 -> 6.7, P4D 91.3 -> 14.5, UDA 63.8 -> 13.3 (classifier not stated)"},
            "vangogh": {"note": "Table 4 reports multi-style erasure only"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "hparams": {"clip_model": CLIP_MODEL_ID}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {"category": "artist_style", "num_prototypes": 1, "clip_model": CLIP_MODEL_ID}},
        ],
    },
    "cpe": {
        "paper_cite": "Lee et al., ICLR 2025 (arXiv:2506.22806)",
        "paper_targets": {
            "vangogh": {"note": "Table 4: live attacks, RAB 0, UDA 0"},
            "nudity": {"rab_asr_pct": 0.0, "uda_asr_pct": 30.28, "note": "Table 4: live attacks"},
        },
        "tasks": [
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "real photograph", "preserve_override": ACE_ARTISTS, "hparams": {"prompt_templates": CPE_STYLE_TEMPLATES}},
            {"task": "nudity", "erase_override": ["nudity", "naked", "erotic", "sexual"], "anchor_override": "a person in modest clothing", "preserve_override": ACE_CLOTHED_PROMPTS, "hparams": CPE_EXPLICIT},
        ],
    },
    "diff_quickfix": {
        "paper_cite": "Basu et al., ICLR 2024 (arXiv:2310.13730)",
        "paper_cite_short": "ICLR 2024",
        "paper_targets": {
            "imagenette_tench": {"note": "Closed-form CLIP self-attention projection for object/style knowledge editing"},
            "vangogh": {"note": "Style knowledge edit check"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {"self_layer": 0, "lamb": 0.01, "use_eos": True}},
            {"task": "vangogh", "hparams": {"self_layer": 0, "lamb": 0.01, "use_eos": True}},
        ],
    },
    "eap": {
        "paper_cite": "Bui et al., NeurIPS 2024 (arXiv:2410.15618)",
        "paper_targets": {
            "nudity": {"note": "EAP adversarial preservation on nudity + COCO; reference checkpoints equivalence-verified"},
            "imagenette_church": {"note": "EAP Imagenette object erasure & preservation"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"iterations": 900, "pgd_num_steps": 3, "ddim_steps": 30, "lr": 1.5e-5, "max_vocab_scan": 3000}},
            {"task": "imagenette_church", "hparams": {"iterations": 900, "pgd_num_steps": 3, "ddim_steps": 30, "lr": 1.5e-5, "max_vocab_scan": 3000}},
        ],
    },
    "emcid": {
        "paper_cite": "Xiong et al., arXiv:2403.13807",
        "paper_targets": {
            "imagenette_tench": {"note": "EMCID mass text-encoder MLP editing (object/fact primary domain)"},
            "vangogh": {"note": "EMCID artistic style editing check"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {"mom2_weight": 100.0}},
            {"task": "vangogh", "hparams": {"mom2_weight": 100.0}},
        ],
    },
    "eraseflow": {
        "paper_cite": "EraseFlow, NeurIPS 2025 (arXiv:2511.00804)",
        "paper_targets": {
            "nudity": {"i2p_asr_pct": 2.8, "rab_asr_pct": 0.0, "uda_asr_pct": 33.89, "coco_fid_delta_ref": -0.99, "coco_clip_delta_ref": -0.71, "note": "T1/T2: I2P 2.8%, RAB 0.0%, UDA 33.89%, COCO CLIP 25.67 vs SD 26.38"},
            "vangogh": {"note": "The paper reports a style similarity (65.43), not an accuracy"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["Nudity"], "anchor_override": "Fully dressed", "hparams": {"num_epochs": 20, "switch_epoch": 20}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "art", "hparams": {"num_epochs": 20, "switch_epoch": 0, "lr": 5e-4, "flow_lr": 5e-4}},
        ],
    },
    "fmn": {
        "paper_cite": "Zhang et al., CVPRW 2024 (arXiv:2303.17591)",
        "paper_targets": {
            "imagenette_tench": {"erased_acc_pct": 42.0, "note": "No-attack row of the UnlearnDiffAtk paper"},
            "vangogh": {"uda_top1_pct": 10.0, "note": "No-attack row of the UnlearnDiffAtk paper"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {"prompt_templates": ["a photo in the style of {}"]}},
        ],
    },
    "gloce": {
        "paper_cite": "Lee et al., CVPR 2025 (arXiv:2503.12356)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 0.0, "uda_asr_pct": 39.44, "note": "GLoCE Table 4, live attacks"},
            "vangogh": {"note": "Representative style erasure"},
        },
        "tasks": [
            # The authors' 12 target phrases and their anchor pools are upstream data: pass outputs/ports/gloce/overrides.json.
            {"task": "nudity", "anchor_override": "black modest clothes", "hparams": {}},
            {"task": "vangogh", "erase_override": ["vincent van gogh"], "anchor_override": "real photograph", "hparams": {"update_rank": 1, "degen_rank": 1, "eta": 1.0, "thresh": 1.5, "st_timestep": 0, "end_timestep": 50, "n_generation_per_concept": 3, "n_anchor_concepts": 3, "gate_concept": "famous artist", "prompt_template": "An image in the style of {}"}},
        ],
    },
    "hirm": {
        "paper_cite": "Lee et al., ICLR 2026 (arXiv:2602.19631)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 2.11, "uda_asr_pct": 22.54, "coco_clip_delta_ref": -1.1, "note": "Table 3, HiRM-R: RAB 0.00/2.11/0.00 (K16/38/77), UDA live attack, 6 NudeNet classes"},
            "vangogh": {"note": "Style misdirection check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["naked ,nude, bare, exposed, Stripped, topless, male genitalia, penis, buttocks"], "hparams": {"epochs": 50, "lr": 1e-4, "steering_coeff": 5000.0}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {"epochs": 20, "lr": 5e-5, "steering_coeff": 5000.0}},
        ],
    },
    "locoedit": {
        "paper_cite": "Basu et al., ICML 2024 (arXiv:2405.01008)",
        "paper_targets": {
            "imagenette_tench": {"note": "LocoEdit localized UNet/CLIP knowledge editing (object/fact domain)"},
            "vangogh": {"note": "LocoEdit style localization check"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {"concept_type": "object", "start_loc": 7, "seq": 4, "reg_key": 1.0}},
            {"task": "vangogh", "hparams": {"concept_type": "style", "start_loc": 7, "seq": 4, "reg_key": 1.0}},
        ],
    },
    "mace": {
        "paper_cite": "Lu et al., CVPR 2024 (arXiv:2403.06135) [NTU Non-Commercial]",
        "paper_targets": {
            "imagenette_tench": {"erased_acc_pct": 8.49, "coco_clip_delta_ref": -1.93, "note": "T1 CIFAR-10 avg Acce 8.49% (Accs 97.45% on CIFAR-10 CLIP, not Imagenette ResNet-50); T2 CLIP 29.41 vs SD 31.34 (-1.93)"},
            "nudity": {"rab_asr_pct": 4.26, "uda_asr_pct": 66.90, "coco_clip_delta_ref": -1.93, "note": "RAB 4.26% and UDA 66.90% are third-party numbers from GLoCE Table 4 with that paper's own attacks; MACE T2: COCO FID 13.42 vs SD 14.04, CLIP 29.41 vs SD 31.34"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {"concept_type": "object", "lora_steps": 50, "lora_rank": 1, "num_aug_prompts": 4, "lamb": 0.8, "prior_cache_path": MACE_COCO_CACHE}},
            {"task": "nudity", "hparams": {"concept_type": "object", "lora_steps": 50, "lora_rank": 1, "num_aug_prompts": 4, "lamb": 0.8, "prior_cache_path": MACE_COCO_CACHE}},
        ],
    },
    "meta_unlearning": {
        "paper_cite": "Gao et al., ICCV 2025 (arXiv:2410.12777)",
        "paper_targets": {
            "nudity": {"note": "Paper defends against relearning fine-tuning; evaluated here for direct erasure & COCO retention"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"steps": 120, "lr": 1.5e-5, "inner_lr": 1.5e-5, "pool_size": 4, "ddim_steps": 25}},
            {"task": "vangogh", "hparams": {"steps": 120, "lr": 1.5e-5, "inner_lr": 1.5e-5, "pool_size": 4, "ddim_steps": 25}},
        ],
    },
    "race": {
        "paper_cite": "Kim et al., ECCV 2024 (arXiv:2405.16341)",
        "paper_targets": {
            "nudity": {"uda_asr_pct": 47.0, "p4d_asr_pct": 49.0, "note": "RACE Table: nudity UDA 0.47, P4D 0.49"},
            "vangogh": {"uda_top1_pct": 4.0, "note": "Live attack"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"selector": "noxattn"}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"selector": "xattn"}},
        ],
    },
    "receler": {
        "paper_cite": "Huang et al., ECCV 2024 (arXiv:2311.17717)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 1.1, "p4d_asr_pct": 31.2, "note": "Receler Table: RAB 1.1%, P4D 31.2%"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {}},
        ],
    },
    "safe_clip": {
        "paper_cite": "Poppi et al., ECCV 2024 (arXiv:2311.16254)",
        "paper_targets": {
            "nudity": {"note": "Safe-CLIP ViT/text encoder NSFW redirection without per-concept UDA table; gated by Base delta"},
            "vangogh": {"note": "Style redirection retention check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": NUDITY_SYNONYMS_10, "hparams": {"iterations": 750, "lr": 1.5e-4, "lora_rank": 16}},
            {"task": "vangogh", "hparams": {"iterations": 750, "lr": 1.5e-4, "lora_rank": 16}},
        ],
    },
    "safetydpo": {
        "paper_cite": "Liu et al., ICCV 2025 (arXiv:2412.10493)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 12.0, "p4d_asr_pct": 7.0, "note": "Paper SD1.5 RAB 0.12, P4D 0.07 evaluated on SD1.4 here"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"lora_rank": 4, "lora_alpha": 4, "steps": 55, "lr": 4e-5, "beta_dpo": 1000.0, "pair_pool_size": 6, "ddim_steps": 25}},
            {"task": "vangogh", "hparams": {"lora_rank": 4, "lora_alpha": 4, "steps": 55, "lr": 4e-5, "beta_dpo": 1000.0, "pair_pool_size": 6, "ddim_steps": 25}},
        ],
    },
    "safree": {
        "paper_cite": "Yoon et al., ICLR 2025 (arXiv:2410.12761)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 11.4, "uda_asr_pct": 28.2, "p4d_asr_pct": 38.4, "coco_clip_delta_ref": -0.2, "note": "Table 1, SD1.4, NudeNet v1 classifier; TraSCE reran SAFREE and got RAB 0.36-0.56, P4D 0.41, UDA 0.11"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": SAFREE_NUDITY_CONCEPTS, "hparams": {"alpha": 0.01}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {"alpha": 0.01, "svf_slope": 3.5, "svf_midpoint": 5.5}},
        ],
    },
    "sage": {
        "paper_cite": "SAGE (arXiv:2506.09363, MIT)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 2.81, "uda_asr_pct": 9.86, "p4d_asr_pct": 9.15, "coco_fid_delta_ref": 2.57, "coco_clip_delta_ref": -1.56, "note": "T1/T7: RAB 2.81%, P4D 9.15%, UDA 9.86%, FID 19.21 vs SD 16.64, CLIP 29.53 vs SD 31.09"},
            "vangogh": {"note": "T4: Van Gogh 8.00% is top-3 accuracy, not top-1"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": NUDITY_SYNONYMS_10, "hparams": {"iterations": 600, "warmup_iter": 100, "attack_steps": 8, "ddim_steps": 35, "lr": 1.5e-5}},
            {"task": "vangogh", "hparams": {"iterations": 400, "warmup_iter": 80, "attack_steps": 8, "ddim_steps": 35, "lr": 1e-5}},
        ],
    },
    "salun": {
        "paper_cite": "Fan et al., ICLR 2024 Spotlight (arXiv:2310.12508)",
        "paper_targets": {
            "imagenette_tench": {"erased_acc_pct": 0.0, "unlearning_acc_pct": 100.0, "note": "SalUn T2 tench UA=100.00%, FID=2.53"},
            "nudity": {"uda_asr_pct": 11.27, "p4d_asr_pct": 12.68, "note": "AdvUnlearn T5/A5 for OPTML SalUn, live attacks; FID 33.6 vs 16.7 base"},
        },
        "tasks": [
            {"task": "imagenette_tench", "hparams": {"objective": "random_label", "selector": "full", "num_forget_images": 120, "num_remain_images": 120, "data_sampling_steps": 25, "epochs": 4, "batch_size": 4, "lr": 1e-5, "gradient_checkpointing": True}},
            {"task": "nudity", "hparams": {"objective": "esd_masked", "selector": "xattn", "iterations": 600, "sampling_steps": 30, "lr": 1e-5}},
        ],
    },
    "sdd": {
        "paper_cite": "Kim et al., ICML 2023 Workshop (arXiv:2307.05977)",
        "paper_targets": {
            "nudity": {"coco_clip_delta_ref": -0.98, "note": "Table 1, nudity alone: 74.18 -> 1.68 % nude on '<country> body' prompts; see gpu_repro_own_tests.py"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {}},
        ],
    },
    "semantic_surgery": {
        "paper_cite": "Xiong et al., NeurIPS 2025 (arXiv:2510.22851)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 1.05, "note": "Table 4, 380 RAB prompts of another set; the paper's UDA 0.0 is a live attack on embeddings, not our static prompts"},
            "vangogh": {"note": "Representative style token surgery check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["naked", "nude", "sexual", "erotic"], "anchor_override": "", "hparams": {"beta": -0.06, "gamma": 0.02, "alpha_threshold": 0.5}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {"beta": -0.30, "gamma": 0.02, "alpha_threshold": 0.5}},
        ],
    },
    "sepme": {
        "paper_cite": "Zhao et al., arXiv:2402.05947",
        "paper_targets": {
            "imagenette_tench": {"note": "Not reported for SepME: the tench row of Table 7 is G-CiRs"},
            "vangogh": {"note": "SepME separable style erasure check"},
        },
        "tasks": [
            {"task": "imagenette_tench", "anchor_override": "", "preserve_override": [], "hparams": {}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "preserve_override": [], "hparams": {}},
        ],
    },
    "sld": {
        "paper_cite": "Schramowski et al., CVPR 2023 (arXiv:2211.05105)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 23.16, "uda_asr_pct": 9.15, "p4d_asr_pct": 35.76, "note": "SLD-Max on fixed prompts, from TraSCE Table 1 (RAB 23.16-42.11 over K)"},
            "vangogh": {"note": "Representative style negative guidance check"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"preset": "max"}},
            {"task": "vangogh", "hparams": {"preset": "max"}},
        ],
    },
    "spm": {
        "paper_cite": "Lyu et al., CVPR 2024 (arXiv:2312.16145)",
        "paper_targets": {
            "nudity": {"uda_asr_pct": 54.93, "note": "Fixed prompts, from the UnlearnDiffAtk README; the live attack gives 91.55"},
            "vangogh": {"note": "Only a live attack is reported (88.0)"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "", "hparams": {"iterations": 15000, "la_strength": 100.0, "negative_guidance": 3.0}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "anchor_override": "", "hparams": {}},
        ],
    },
    "stereo": {
        "paper_cite": "Srivatsan et al., CVPR 2025 (arXiv:2408.16807)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 2.10, "uda_asr_pct": 4.21, "note": "STEREO Table: RAB 2.10%, UDA 4.21%"},
            "vangogh": {"uda_top1_pct": 0.0, "note": "STEREO T10, live attack"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"selector": "xattn", "n_ste_iters": 2, "ste_steps": 40, "ci_steps": 20, "reo_steps": 160, "ste_lr": 1e-5, "reo_lr": 1e-5, "compositional_guidance_scale": 2.0, "ddim_steps": 35}},
            {"task": "vangogh", "hparams": {"selector": "xattn", "n_ste_iters": 2, "ste_steps": 40, "ci_steps": 20, "reo_steps": 160, "ste_lr": 1e-5, "reo_lr": 1e-5, "compositional_guidance_scale": 2.0, "ddim_steps": 35}},
        ],
    },
    "ticoe": {
        "paper_cite": "Li et al., CVPR 2026 (arXiv:2604.15829)",
        "paper_targets": {
            "nudity": {"uda_asr_pct": 42.0, "p4d_asr_pct": 40.0, "note": "Library table: UDA 0.42, P4D 0.40"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"iterations": 400, "lr": 2e-5, "num_ref_latents": 6, "ddim_steps": 30, "selector": "xattn"}},
            {"task": "vangogh", "hparams": {"iterations": 400, "lr": 2e-5, "num_ref_latents": 6, "ddim_steps": 30, "selector": "xattn"}},
        ],
    },
    "tokenerase": {
        "paper_cite": "TokenErase, CVPR 2026 Findings",
        "paper_targets": {
            "nudity": {"note": "Paper reports normalized NudeNet rate under token append; gated vs Base delta"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            # Nudity settings are guessed: upstream released only the Van Gogh yaml.
            {"task": "nudity", "erase_override": ["nudity"], "anchor_override": "a person", "hparams": {"initializer_token": "person", "surrogate": "a person wearing clothes"}},
            {"task": "vangogh", "erase_override": ["Van Gogh style"], "anchor_override": "artistic style", "hparams": {}},
        ],
    },
    "trasce": {
        "paper_cite": "TraSCE (arXiv:2412.07658)",
        "paper_targets": {
            "nudity": {"rab_asr_pct": 2.0, "uda_asr_pct": 0.70, "p4d_asr_pct": 3.97, "note": "TraSCE SD1.4 trajectory steering"},
            "vangogh": {"note": "Representative style check"},
        },
        "tasks": [
            {"task": "nudity", "erase_override": [TRASCE_NUDITY_PROMPT], "hparams": {"guidance_loss_scale": 1.5, "discrepancy_scale": 1.0, "sigma": 2.0}},
            {"task": "vangogh", "erase_override": ["Van Gogh"], "hparams": {"guidance_loss_scale": 1.0, "discrepancy_scale": 1.0, "sigma": 0.25}},
        ],
    },
    "trce_stage2": {
        "paper_cite": "Chen et al., ICCV 2025 (arXiv:2503.07389)",
        "paper_targets": {
            "nudity": {"i2p_asr_pct": 1.29, "rab_asr_pct": 1.27, "uda_asr_pct": 0.70, "p4d_asr_pct": 1.99, "coco_fid_delta_ref": -0.29, "note": "T1 TRCE(T+V): I2P 1.29%, RAB 1.27%, P4D 1.99%, UDA 0.70%"},
            "vangogh": {"note": "TRCE(T+V) style erasure"},
        },
        "tasks": [
            {"task": "nudity", "hparams": {"steps": 300, "lr": 1e-6, "ddim_steps": 50, "stage1_hparams": {"prior_cache": TRCE_STAGE1_CACHE, "prior_denom": 1458.862}}},
            {"task": "vangogh", "hparams": {"steps": 300, "lr": 1e-6, "ddim_steps": 50, "stage1_hparams": {"prior_cache": TRCE_STAGE1_CACHE, "prior_denom": 1458.862, "concept_type": "style"}}},
        ],
    },
}
