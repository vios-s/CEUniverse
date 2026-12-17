# Architecture

How a run works, which parts are shared, and how results are checked. To write a method, see [Adding a method](adding_a_method.md).

```mermaid
flowchart LR
    S["RunSpec (JSON)"] --> R["runner.py"]
    G["registry.py<br/>built-in methods + plugins"] --> R
    B["backbones/<br/>SD 1.x, 2.x, FLUX"] --> R
    O["ops/<br/>shared maths"] --> R
    R --> D["Run folder + DONE.json"]
    D --> A["eval/artifacts.py<br/>one loader"]
    A --> E["eval/<br/>images, metrics, attacks"]
```

## Code layout

| Path | Content |
|---|---|
| `src/ceu/spec.py` | Schemas: `RunSpec` (input), `MethodEntry` (manifest), `Done` (output record) |
| `src/ceu/runner.py` | Runs one method and writes its folder |
| `src/ceu/registry.py` | Finds methods: built-in, non-commercial, then installed plugins |
| `src/ceu/backbones/` | One interface over SD UNets and the FLUX transformer, plus tiny random models for tests |
| `src/ceu/ops/` | Closed-form solvers, guidance targets, parameter selection, LoRA, attention capture, saliency masks |
| `src/ceu/methods/`, `src/ceu/methods_nc/` | One file per method. `methods_nc/` holds the non-commercial ones |
| `src/ceu/eval/` | Image generation, loading of saved runs, metrics and attacks |
| `methods/*.yaml` | One manifest per method: paper, source, licence, backbones, presets. `src/ceu/data/methods/` is the packaged copy |
| `tests/reference/` | The authors' computations written out on tiny models, for comparison |

## What happens in `ceu run`

1. The spec is validated. Fields the method does not accept, or a backbone it does not support, are refused.
2. The preset's settings are read, and `hparams` from the spec override them. Unknown names are refused too. Only then are the weights loaded.
3. The method edits the model in `<out_dir>.partial/`.
4. Results are saved and hashed, `DONE.json` is written last, and the folder is renamed to `<out_dir>`.

A folder with `DONE.json` is therefore complete. If a run fails, the `.partial` folder stays with `FAILED.json` and `run.log`. A non-empty `out_dir` is never overwritten, but a leftover `.partial` folder is deleted, so never give two running jobs the same `out_dir`.

`DONE.json` records the spec, seed, library versions, git commit, GPU, time, peak memory, and the SHA-256 of the base model and of every output file.

## What a run saves

| File | Content |
|---|---|
| `edited.safetensors`, `delta.json` | The changed weights in full, not as differences, so loading is exact. `delta.json` records the hash of the base model |
| `lora_adapter/` | Adapter weights and config |
| `hook_config.json`, `hook_tensors.safetensors` | Settings and data of inference-time methods |

`ceu.eval.generate.load_eval_backbone(base, delta_dir=run_dir)` restores any of them, and refuses a base model with other weights than the run used. The metrics and attacks use it too, so a new method works with them. The exception is the white-box attacks, which refuse methods that hook the text encoder.

## Backbones

`load_backbone` reads `model_index.json` and picks the backbone. Methods work through the interface in [`backbones/base.py`](../src/ceu/backbones/base.py), and select weights by role:

| Role | SD UNet | FLUX |
|---|---|---|
| `text_kv` | Cross-attention `to_k`, `to_v` | Text projections (`context_embedder`, pooled `text_embedder`) |
| `text_attn` | All cross-attention weights | The text side of the attention blocks |
| `non_text` | Everything except cross-attention | Everything except the text side |
| `all` | The whole UNet | The whole transformer |
| `text_encoder` | CLIP text encoder (both on SDXL) | CLIP and T5 |

SD 1.4 is the tested base model. SD 1.5 has the same architecture. SD 2.x, SDXL and FLUX.1-dev are experimental, see [Results](results.md).

SDXL needs a pooled text embedding and the image size in every UNet call. They travel with the prompt in `TextCond`; a method that calls the UNet itself passes `**unet_inputs(cond)` instead of `encoder_hidden_states`.

## How methods are checked

1. **Against the authors' code.** A test compares losses, gradients or edited weights with the authors' computation on a tiny model, offline. Where the authors released weights, we also compare on the real model.
2. **Against the paper.** Each method runs with the paper's settings. Its [report](repro/) shows our numbers next to the paper's, on the paper's base model.

The status in each report (reproduced, close, partly, weak, not reproduced) is defined in [Results](results.md). Shortfalls are reported as they are.

Nudity rates depend on the detector threshold, the list of classes and the sampler. Compare them only when all three are the same.
