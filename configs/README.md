# Ready-to-Run Example `RunSpec` Configs

Each JSON file in this directory is a valid `ceu.spec.RunSpec` payload ready for `ceu run <config.json>`.
Point `backbone.path` to your local Hugging Face Diffusers directory (or create a tiny synthetic model first with `ceu make-tiny assets/models/tiny_sd`):

```bash
ceu run configs/uce_sd14_vangogh.json
```

All outputs are written atomically to `outputs/examples/<name>/` with a complete `DONE.json` provenance manifest.

## Included Examples

- `uce_sd14_vangogh.json` — Closed-form UCE artist style erasure (`delta` output)
- `esd_sd14_nudity.json` — ESD-x negative-guidance cross-attention fine-tuning (`delta` output)
- `advunlearn_sd14_nudity.json` — Adversarial CLIP text-encoder unlearning (`text_encoder` output)
- `cpe_sd14_vangogh.json` — Gated residual attention LoRA (`lora_adapter/` output)
- `safree_sd14_nudity.json` — Training-free SVD toxic subspace projection (`hook_config` output)
- `eraseanything_flux_vangogh.json` — FLUX.1-dev dual-stream PEFT LoRA unlearning (`lora` + merged `delta`)
