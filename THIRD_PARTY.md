# Third-Party Code and Algorithmic Provenance

All code in CEUniverse is written from scratch unless explicitly noted below. Original repositories (`reference`, `reference`, `erase-eval`, and published method repos) are **never imported at runtime**; any literal transcription of an original update rule used solely as a unit-test oracle lives under `tests/reference/` and is recorded here.

| Component | Source URL & Commit / Ref | Licence | Files in CEUniverse | Relationship |
|---|---|---|---|---|
| `erase-eval` | `https://github.com/fmp453/erase-eval` (`@37426f4` + `reference` patch) | **No LICENSE file** (do not copy verbatim; transcribe only as test references) | `tests/test_backbone_sd.py::_erase_eval_cross_attn_order`, `src/ceu/backbones/sd_unet.py::cross_attn_layers` | Transcribed block traversal order via `reference/scripts/uce_rebuild.py` (Yuyang, MIT) as test oracle / equivalence ordering only |
| `UCE` & `uce_rebuild.py` | `https://github.com/rohitgandikota/unified-concept-editing`; `reference/scripts/uce_rebuild.py` (author: Yuyang) | MIT (official UCE); MIT (author Yuyang, permission given 2026-12-07) | `src/ceu/methods/uce.py`, `tests/reference/uce_token_loop.py` | `src/ceu/methods/uce.py` ported from `uce_rebuild.py`; `tests/reference/uce_token_loop.py` transcribed from `uce_rebuild.py::selftest::reference` and `erase-eval/train_methods/train_uce.py` strictly as a float64 test oracle |
| I2P & COCO-30k captions | `AIML-TUDA/i2p` (`I2P_prompts_4703.csv`); MS-COCO 2014 captions (`coco_30k.csv`) copied read-only from `reference/assets/external/MACE/prompts_csv/` | MIT (I2P); CC-BY-4.0 (COCO captions) | `assets/datasets/i2p/`, `assets/datasets/coco30k_captions/` | Shared prompt CSV datasets with `README.md` and `SHA256SUMS` |
| `reference` env pins | `reference/jobs/requirements-gen.txt` (author: Yuyang) | MIT (author Yuyang) | `jobs/requirements-legacy-gen.txt` | Copied for legacy stack probe reference |
| `RECE` | `https://github.com/CharlesGong12/RECE` (`train.py`, `close_form_emb_regzero`, `edit_model_adversarial`) | Apache-2.0 | `src/ceu/methods/rece.py`, `tests/reference/rece_reference.py` | Clean-room reimplementation in `src/ceu/methods/rece.py` (`float64` `torch.linalg.solve` + `NormalEquations`); `tests/reference/rece_reference.py` transcribed strictly as unit-test/equivalence oracle with Apache-2.0 attribution |
| `ChaoGong/RECE` weights & `imagenette.csv` | `https://huggingface.co/ChaoGong/RECE` (`nudity_ep2.pt`, `Church_ep0.pt`); `CharlesGong12/RECE/dataset/imagenette.csv` | Weights: no licence stated on HF card (code repo Apache-2.0; internal research reference only, do not redistribute); `imagenette.csv`: Apache-2.0 | `assets/datasets/checkpoints/rece_official/`, `assets/datasets/imagenette_prompts/` | Shared reference weights & prompt set (`README.md` + `SHA256SUMS`); converted deltas under `outputs/methods/rece_official/` |
| `SPEED` | `https://github.com/Ouxiang-Li/SPEED` | Apache-2.0 | *(none yet)* | Planned reimplementation |
| `TRCE` | `https://github.com/ddgoodgood/TRCE` | None stated in repo | *(none yet)* | Planned reimplementation |
| `ESD` | `https://github.com/rohitgandikota/erasing` | MIT | *(none yet)* | Planned reimplementation |
| `SalUn` | `https://github.com/OPTML-Group/Unlearn-Saliency` | MIT | *(none yet)* | Planned reimplementation |
| `SDD` | `https://github.com/nannullna/safe-diffusion` | MIT | *(none yet)* | Planned reimplementation |
| `AC` (Ablating Concepts) | `https://github.com/nupurkmr9/concept-ablation` | MIT | *(none yet)* | Planned reimplementation |
| `EraseFlow` | `https://github.com/Abhiramkns/EraseFlow` | None stated in repo | *(none yet)* | Planned reimplementation |
| `MACE` | `https://github.com/Shilin-LU/MACE` | **NTU NTUITIVE Non-Commercial** | *(none yet)* | Planned port in `src/ceu/methods_nc/` |
| `ANT` | `https://github.com/lileyang1210/ANT` | **NTU NTUITIVE Non-Commercial** | *(none yet)* | Planned port in `src/ceu/methods_nc/` |
| `AdvUnlearn` | `https://github.com/OPTML-Group/AdvUnlearn` | CC-BY-4.0 | *(none yet)* | Planned reimplementation |
| `SAGE` | `https://github.com/KevinLight831/SAGE` | MIT | *(none yet)* | Planned reimplementation |
| `SPM` | `https://github.com/Con6924/SPM` | Apache-2.0 | *(none yet)* | Planned reimplementation |
| `AEGIS` | `https://github.com/Feng-peng-Li/AEGIS` | CC-BY-4.0 | *(none yet)* | Planned reimplementation |
