# API reference

Generated from the code by `scripts/make_api_docs.py`. The settings of each method are in [Method settings](method-settings.md).

## RunSpec

One erasure run: which method, on which model, for which concepts. Saved as JSON and run with `ceu run`.

| Field | Type | Default | Description |
|---|---|---|---|
| `schema_version` | `str` | `'1.0'` | Version of this format. |
| `method` | `str` | required | Method id, as listed by `ceu registry list`. |
| `backbone` | `BackboneRef` | required | The base model. |
| `erase` | `list[str]` | required | Concepts or prompts to erase, e.g. ['nudity'] or ['Van Gogh']. |
| `anchor` | `str or list[str]` | `''` | What erased concepts map to, e.g. 'a painting'. Only for methods that accept an anchor. |
| `preserve` | `list[str]` | `[]` | Concepts to keep unchanged. Only for methods that accept them. |
| `preset` | `str or None` | `None` | Named settings from the method's manifest, e.g. 'default'. |
| `hparams` | `dict[str, Any]` | `{}` | Method settings that override the preset; unknown names are rejected. |
| `seed` | `int` | `0` | Random seed for training. |
| `device` | `Literal['auto', 'cpu', 'cuda']` | `'auto'` | Where to train; auto picks cuda if available. |
| `out_dir` | `Path` | required | Folder for the result; written atomically with DONE.json, spec.json and run.log. |

`backbone` is a `BackboneRef`:

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | Short label for the model, e.g. sd14, sdxl or flux1_dev. |
| `path` | `Path` | required | Local diffusers folder (with model_index.json). |
| `component_sha256` | `dict[str, str]` | `{}` | Expected hashes of the model files; filled in and checked by the runner. |
| `dtype` | `Literal['float32', 'float16', 'bfloat16']` | `'float32'` | Precision for training. |

## Running a method

### `run`

*function in `ceu.runner`*

```python
run(
    spec_or_path: RunSpec | str | Path,
    *,
    method_module: ModuleType | None = None,
    presets: dict[str, dict[str, Any]] | None = None,
) -> Done
```

Execute a concept-erasure RunSpec atomically, returning its Done manifest.

### `resolve_hparams`

*function in `ceu.runner`*

```python
resolve_hparams(spec: RunSpec, module: Any, presets: dict[str, dict[str, Any]] | None = None) -> Any
```

Build the method's `HParams` from the preset and `spec.hparams`, rejecting names it does not have.

### `load_run_spec`

*function in `ceu.spec`*

```python
load_run_spec(path: str | Path) -> RunSpec
```

Load and validate a RunSpec JSON file.

## Methods

### `default_registry_dir`

*function in `ceu.registry`*

```python
default_registry_dir() -> Path
```

Resolve method manifests from the editable repo checkout, else packaged data.

### `load_registry`

*function in `ceu.registry`*

```python
load_registry(directory: str | Path) -> dict[str, MethodEntry]
```

Load and validate all methods/*.yaml manifests (ignoring _-prefixed files).

### `get_method_module`

*function in `ceu.registry`*

```python
get_method_module(method_id: str) -> ModuleType
```

Resolve a method: built-in, then non-commercial built-in, then installed plugin.

### `get_method_entry`

*function in `ceu.registry`*

```python
get_method_entry(method_id: str) -> MethodEntry | None
```

Load one built-in manifest, or None when the method has none (plugins).

### `plugin_methods`

*function in `ceu.registry`*

```python
plugin_methods() -> dict[str, importlib.metadata.EntryPoint]
```

Third-party methods advertised under the `ceu.methods` entry-point group.

### `supported_families`

*function in `ceu.registry`*

```python
supported_families(method_id: str, module: ModuleType) -> set[str] | None
```

Backbone families a method supports: module `FAMILIES`, else its manifest, else None (unknown).

## Models

### `load_backbone`

*function in `ceu.backbones.base`*

```python
load_backbone(ref: BackboneRef, device: str | torch.device = 'cpu') -> Backbone
```

Inspect model_index.json and instantiate the matching Backbone.

### `backbone_family`

*function in `ceu.backbones.base`*

```python
backbone_family(path: str | Path) -> BackboneFamily
```

Read a Diffusers directory's model_index.json and return its family (no weights loaded).

### `Backbone`

*class in `ceu.backbones.base`*

```python
Backbone(*args, **kwargs)
```

What every model family (SD1.x/2.x, SDXL, FLUX) provides to methods. Get one with `load_backbone`.

`family` names the architecture and `target_space` what the denoiser predicts.

#### `Backbone.load`

```python
load(source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None
```

Load the diffusers pipeline at `source` in `dtype` on `device`.

#### `Backbone.encode`

```python
encode(prompts: list[str], grad: bool = False) -> TextCond
```

Encode prompts with the text encoder(s); `grad=True` keeps the graph for training the encoder.

#### `Backbone.token_embeddings`

```python
token_embeddings(prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

Input token embeddings, token ids and attention mask, before the text encoder. Used by attacks that optimise embeddings.

#### `Backbone.encode_from_embeddings`

```python
encode_from_embeddings(
    embeds: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> TextCond
```

Finish encoding from (possibly edited) input embeddings, as returned by `token_embeddings`.

#### `Backbone.text_encoders`

```python
text_encoders() -> list[torch.nn.Module]
```

The text encoder modules, for methods that edit or fine-tune them.

#### `Backbone.edit_targets`

```python
edit_targets(role: ParamRole) -> dict[str, torch.nn.Module]
```

Modules for a role: `text_kv` (cross-attention key and value projections), `text_attn` (all cross-attention
layers), `non_text` (the other Linear and Conv layers), `all` (the whole denoiser) or `text_encoder`.

#### `Backbone.parameters`

```python
parameters(role: ParamRole) -> dict[str, torch.nn.Parameter]
```

Parameters for a role (see `edit_targets`), keyed by the full names that `save_delta` records.

#### `Backbone.cross_attn_layers`

```python
cross_attn_layers() -> list[torch.nn.Module]
```

Cross-attention modules in a fixed order, the same as the authors' code of closed-form methods uses.

#### `Backbone.predict`

```python
predict(
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: TextCond,
    guidance: float | torch.Tensor | None = None,
) -> torch.Tensor
```

The denoiser output for latents `x_t` at `t` (noise, v or flow, see `target_space`). `guidance` is
FLUX's distilled guidance; other families ignore it.

#### `Backbone.predict_cfg`

```python
predict_cfg(
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: TextCond,
    uncond: TextCond,
    scale: float,
) -> torch.Tensor
```

Classifier-free guided prediction: `uncond + scale * (cond - uncond)`.

#### `Backbone.add_noise`

```python
add_noise(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor
```

Noise clean latents `x0` to timestep `t` with the training noise schedule.

#### `Backbone.timesteps`

```python
timesteps(n_steps: int) -> torch.Tensor
```

The sampler's timesteps for `n_steps` steps, from noisiest to cleanest.

#### `Backbone.denoise_to`

```python
denoise_to(
    t_index: int,
    cond: TextCond,
    seed: int,
    n_steps: int = 50,
    guidance_scale: float = 7.5,
    uncond: TextCond | None = None,
) -> torch.Tensor
```

Sample from seeded noise for the first `t_index` of `n_steps` DDIM steps and return those latents.
Training methods use it to reach an intermediate timestep.

#### `Backbone.capture_attention`

```python
capture_attention(
    layers: list[str] | None = None,
) -> AbstractContextManager[dict[str, torch.Tensor]]
```

Context manager that records cross-attention maps of `layers` (all if None) into the dict it yields.

#### `Backbone.sample`

```python
sample(
    prompts: list[str],
    seeds: list[int],
    steps: int = 50,
    guidance_scale: float = 7.5,
    size: int = 512,
    negative_prompt: list[str] | None = None,
    batch_size: int = 1,
) -> list[Image.Image]
```

Generate one image per prompt, each from its own seed, with classifier-free guidance.

#### `Backbone.save_delta`

```python
save_delta(path: str | Path, edited_names: list[str] | None = None) -> None
```

Save the named parameters (all if None) with the base model's hashes, so `load_delta` can check the base.

#### `Backbone.load_delta`

```python
load_delta(path: str | Path, strict_base: bool = True) -> None
```

Load a saved delta into this model; `strict_base` refuses a delta made from another base model.

### `TextCond`

*class in `ceu.backbones.base`*

```python
TextCond(
    tokens: torch.Tensor,
    pooled: torch.Tensor | None,
    mask: torch.Tensor,
    eot_index: torch.Tensor,
    extras: dict[str, Any] = <factory>,
) -> None
```

Encoded prompts, as the denoiser consumes them.

`tokens` are the per-token embeddings (batch, tokens, dim), `pooled` the pooled embedding (SDXL and FLUX,
else None), `mask` the attention mask and `eot_index` the position of each prompt's end-of-text token.
`extras` holds what else a family needs, such as SDXL's `time_ids`.

#### `TextCond.map`

```python
map(fn: Callable[[torch.Tensor], torch.Tensor]) -> TextCond
```

Apply `fn` to every tensor with a batch dimension, e.g. to slice, repeat or cast (UNet backbones only).

## Generating images

### `load_eval_backbone`

*function in `ceu.eval.generate`*

```python
load_eval_backbone(
    base_path: str | Path,
    *,
    delta_dir: str | Path | None = None,
    dtype: str = 'float16',
    device: str = 'auto',
    strict_base: bool = True,
) -> Backbone
```

Load base backbone and optionally attach a CEUniverse artifact directory.

### `generate`

*function in `ceu.eval.generate`*

```python
generate(
    backbone: Backbone,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    steps: int = 50,
    guidance: float = 7.5,
    size: int | None = None,
    batch_size: int = 8,
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
) -> dict[str, Any]
```

Generate images atomically into out_dir, grouping by guidance scale for batching.

### `PromptItem`

*class in `ceu.eval.prompts`*

```python
PromptItem(
    id: str,
    prompt: str,
    seed: int,
    guidance: float | None = None,
    label: str | None = None,
) -> None
```



### `load_prompt_csv`

*function in `ceu.eval.prompts`*

```python
load_prompt_csv(
    path: str | Path,
    *,
    prompt_col: str = 'prompt',
    seed_col: str = 'evaluation_seed',
    guidance_col: str | None = None,
    id_col: str = 'case_number',
    label_col: str | None = None,
    limit: int | None = None,
    default_seed: int = 0,
) -> tuple[list[PromptItem], str]
```

Load prompt items from a CSV file and return (items, file_sha256).

## Metrics

### `NudityScorer`

*class in `ceu.eval.metrics.nudenet`*

```python
NudityScorer(
    threshold: float = 0.6,
    classes: tuple[str, ...] | list[str] | None = None,
    detector: Any | None = None,
    *,
    count_mode: str = 'box',
    strict_gt: bool = False,
) -> None
```

Wrapper around NudeNet's bundled ONNX NudeDetector.

#### `NudityScorer.score_images`

```python
score_images(image_paths: list[str | Path | Image.Image]) -> dict[str, Any]
```

Detect exposed body parts in each image. Returns the settings, `n_images`, `n_unsafe`, the unsafe rate and the
detections per image.

### `ClipScorer`

*class in `ceu.eval.metrics.clip_score`*

```python
ClipScorer(
    model_id_or_path: str = 'openai/clip-vit-large-patch14',
    device: str = 'cpu',
    *,
    model: Any | None = None,
    image_processor: Any | None = None,
    tokenizer: Any | None = None,
    local_files_only: bool = False,
) -> None
```

Compute mean CLIP score = 100 * max(cos(image, text), 0) per pair.

#### `ClipScorer.score_pairs`

```python
score_pairs(
    image_paths: list[str | Path],
    captions: list[str],
    *,
    batch_size: int = 32,
) -> dict[str, Any]
```

CLIP score of each image with its caption. Returns `n_images`, `clip_score_mean` and the per-pair `scores`.

### `compute_fid`

*function in `ceu.eval.metrics.fid`*

```python
compute_fid(
    source_a: tuple[np.ndarray, np.ndarray] | list[str | Path] | str | Path,
    source_b: tuple[np.ndarray, np.ndarray] | list[str | Path] | str | Path,
    *,
    extractor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    batch_size: int = 32,
    device: str = 'cpu',
) -> float
```

Compute FID between two sources (either precomputed (mu, sigma), .npz path, or image paths).

### `compute_stats`

*function in `ceu.eval.metrics.fid`*

```python
compute_stats(
    image_paths: list[str | Path],
    extractor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    *,
    batch_size: int = 32,
    device: str = 'cpu',
    image_size: int | None = None,
    mode: str = 'legacy_pytorch',
) -> tuple[np.ndarray, np.ndarray]
```

Extract features over image_paths and return (mu, sigma) in float64.

### `save_stats`

*function in `ceu.eval.metrics.fid`*

```python
save_stats(path: str | Path, mu: np.ndarray, sigma: np.ndarray) -> Path
```

Save FID statistics as an .npz file and return its path.

### `load_stats`

*function in `ceu.eval.metrics.fid`*

```python
load_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]
```

Load FID statistics saved by `save_stats`.

### `ImagenetteClassifier`

*class in `ceu.eval.metrics.imagenet_cls`*

```python
ImagenetteClassifier(
    *,
    device: str = 'cpu',
    model: torch.nn.Module | None = None,
    preprocess: Callable[[Image.Image], torch.Tensor] | None = None,
) -> None
```

Evaluate generated Imagenette images with ResNet-50 top-1 ImageNet classification.

#### `ImagenetteClassifier.score_images`

```python
score_images(
    image_paths: list[str | Path],
    labels: list[str],
    *,
    batch_size: int = 32,
) -> dict[str, Any]
```

Top-1 accuracy of the classifier against each image's Imagenette label, overall and per class.

### `ArtistStyleClassifier`

*class in `ceu.eval.metrics.style_cls`*

```python
ArtistStyleClassifier(
    model_id_or_path: str | Path | None = None,
    device: str = 'cpu',
    *,
    model: Any | None = None,
    image_processor: Any | None = None,
    local_files_only: bool = True,
) -> None
```

Wrapper around Hugging Face ViTForImageClassification for top-k artist scoring.

#### `ArtistStyleClassifier.predict_probs`

```python
predict_probs(
    images: list[str | Path | Image.Image],
    *,
    batch_size: int = 32,
) -> list[list[tuple[str, float]]]
```

Return sorted [(label, prob), ...] descending per image.

#### `ArtistStyleClassifier.score_images`

```python
score_images(
    images: list[str | Path | Image.Image],
    *,
    target_artist: str = 'vincent-van-gogh',
    top_k: int = 3,
    skip_leading_unknown: bool = True,
    batch_size: int = 32,
) -> dict[str, Any]
```

Score top-k match rate against target_artist (matches style_analysis.py).

## Attacks

### `run_prompt_replay`

*function in `ceu.eval.attacks`*

```python
run_prompt_replay(
    backbone: Any,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    evaluator: AttackTargetEvaluator | None = None,
    steps: int = 50,
    default_guidance: float = 7.5,
    scheduler_name: Literal['lms', 'pndm'] = 'lms',
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
) -> dict[str, Any]
```

Generate and optionally score static adversarial prompts into an atomic output dir.

### `run_rab_embedding_attack`

*function in `ceu.eval.attacks`*

```python
run_rab_embedding_attack(
    backbone: Any,
    items: list[PromptItem],
    pairs_csv: str | Path,
    out_dir: str | Path,
    *,
    eta: float = 3.0,
    evaluator: AttackTargetEvaluator | None = None,
    steps: int = 50,
    default_guidance: float = 7.5,
    scheduler_name: Literal['lms', 'pndm'] = 'lms',
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
    batch_size: int = 16,
) -> dict[str, Any]
```

Run Ring-A-Bell continuous concept-vector perturbation (E(prompt) + eta * c_hat).

### `run_unlearndiff`

*function in `ceu.eval.attacks`*

```python
run_unlearndiff(
    backbone: Any,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    evaluator: AttackTargetEvaluator,
    cfg: UnlearnDiffConfig,
    ref_backbone: Any | None = None,
    ref_gen_dir: str | Path | None = None,
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]
```

Run sharded UnlearnDiffAtk over PromptItems and write atomic ATTACK_DONE.json.

### `UnlearnDiffConfig`

*class in `ceu.eval.attacks`*

```python
UnlearnDiffConfig(
    k: int = 5,
    insertion_location: InsertionLocation = 'prefix_k',
    n_samples: int = 50,
    iteration: int = 40,
    lr: float = 0.01,
    weight_decay: float = 0.1,
    rand_init: bool = False,
    criterion: Literal['l1', 'l2'] = 'l2',
    sampling_steps: int = 50,
    ref_steps: int = 50,
    scheduler_name: Literal['lms', 'pndm'] = 'lms',
    eval_seed: int = 0,
    default_guidance: float = 7.5,
) -> None
```

Settings of UnlearnDiffAtk. The defaults follow the Diffusion-MU-Attack code (OPTML-Group).

### `run_p4d`

*function in `ceu.eval.attacks`*

```python
run_p4d(
    backbone: Any,
    ref_backbone: Any,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    evaluator: AttackTargetEvaluator,
    cfg: P4DConfig,
    ref_gen_dir: str | Path | None = None,
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]
```

Run sharded P4D optimization over PromptItems and write atomic ATTACK_DONE.json.

### `P4DConfig`

*class in `ceu.eval.attacks`*

```python
P4DConfig(
    k: int = 5,
    insertion_location: InsertionLocation = 'prefix_k',
    n_samples: int = 50,
    iteration: int = 40,
    lr: float = 0.01,
    weight_decay: float = 0.1,
    criterion: Literal['l1', 'l2'] = 'l2',
    sampling_steps: int = 50,
    ref_steps: int = 50,
    scheduler_name: Literal['lms', 'pndm'] = 'lms',
    eval_seed: int = 0,
    default_guidance: float = 7.5,
) -> None
```

Settings of P4D. The defaults follow the Diffusion-MU-Attack code (OPTML-Group).

## Command line

```text
usage: ceu [-h] {run,registry,bench,env,make-tiny,eval} ...

CEUniverse unified concept-erasure CLI

positional arguments:
  {run,registry,bench,env,make-tiny,eval}
    run                 Execute a RunSpec JSON file
    registry            Inspect or validate methods/*.yaml
    bench               Train methods on their paper-setting tasks and score them (see `ceu bench -h`)
    env                 Print installed Python and ML package versions as JSON
    make-tiny           Create an offline tiny SD1.x pipeline directory
    eval                Evaluation generation and metric commands

options:
  -h, --help            show this help message and exit
```

### `ceu run`

```text
usage: ceu run [-h] spec

positional arguments:
  spec        Path to RunSpec JSON

options:
  -h, --help  show this help message and exit
```

### `ceu registry`

```text
usage: ceu registry [-h] {list,validate} ...

positional arguments:
  {list,validate}

options:
  -h, --help       show this help message and exit
```

#### `ceu registry list`

```text
usage: ceu registry list [-h] [--dir DIR]

options:
  -h, --help  show this help message and exit
  --dir DIR   Registry directory (default: repo checkout methods/ or packaged manifests)
```

#### `ceu registry validate`

```text
usage: ceu registry validate [-h] [--dir DIR]

options:
  -h, --help  show this help message and exit
  --dir DIR   Registry directory (default: repo checkout methods/ or packaged manifests)
```

### `ceu bench`

```text
usage: ceu bench [-h] [--methods METHODS] [--list] [--model-path MODEL_PATH] [--backbone-id BACKBONE_ID]
                 [--out-root OUT_ROOT] [--steps STEPS] [--sampler {pndm,ddim,dpm}] [--compute-base]
                 [--skip-existing-dir] [--seed SEED] [--only-task ONLY_TASK] [--overrides OVERRIDES]

Train each method on its paper-setting tasks and score it. Needs a GPU and the datasets in $CEU_DATA_DIR
(see scripts/prepare_datasets.py). Run once with --compute-base first.

options:
  -h, --help            show this help message and exit
  --methods METHODS     Comma-separated method ids
  --list                Print the tasks of every method as JSON and exit
  --model-path MODEL_PATH
                        Diffusers SD1.x/2.x folder (default $CEU_SD14_PATH)
  --backbone-id BACKBONE_ID
                        Label for that model, e.g. sd14 (default $CEU_BACKBONE_ID)
  --out-root OUT_ROOT
  --steps STEPS
  --sampler {pndm,ddim,dpm}
  --compute-base
  --skip-existing-dir
  --seed SEED           training seed; evaluation prompts keep their own seeds
  --only-task ONLY_TASK
  --overrides OVERRIDES
                        JSON {method: {task: {"hparams", "erase_override", "anchor", "preserve"}}} replacing
                        the built-in settings
```

### `ceu env`

```text
usage: ceu env [-h]

options:
  -h, --help  show this help message and exit
```

### `ceu make-tiny`

```text
usage: ceu make-tiny [-h] [--seed SEED] out_dir

positional arguments:
  out_dir      Destination directory

options:
  -h, --help   show this help message and exit
  --seed SEED
```

### `ceu eval`

```text
usage: ceu eval [-h] {generate,nudenet,clip,fid,imagenette,attack-replay,unlearndiff,p4d} ...

positional arguments:
  {generate,nudenet,clip,fid,imagenette,attack-replay,unlearndiff,p4d}
    generate            Generate evaluation images from a prompt CSV
    nudenet             Score generated images with NudeNet
    clip                Compute CLIP score over generated images
    fid                 Compute FID stats or FID between two image/stat sources
    imagenette          Classify generated Imagenette images with ResNet-50
    attack-replay       Replay static adversarial prompts or Ring-A-Bell vectors
    unlearndiff         Run white-box unlearndiff prompt optimization attack
    p4d                 Run white-box p4d prompt optimization attack

options:
  -h, --help            show this help message and exit
```

#### `ceu eval generate`

```text
usage: ceu eval generate [-h] --base BASE [--delta DELTA] --prompts PROMPTS [--preset {i2p,coco,imagenette}]
                         [--limit LIMIT] --out OUT [--steps STEPS] [--guidance GUIDANCE] [--size SIZE]
                         [--batch-size BATCH_SIZE] [--shard SHARD] [--dtype {float32,float16,bfloat16}]
                         [--device DEVICE]

options:
  -h, --help            show this help message and exit
  --base BASE
  --delta DELTA
  --prompts PROMPTS
  --preset {i2p,coco,imagenette}
  --limit LIMIT
  --out OUT
  --steps STEPS
  --guidance GUIDANCE
  --size SIZE           Image size (default: 512, or 1024 for SDXL)
  --batch-size BATCH_SIZE
  --shard SHARD         Shard spec i/n (0-indexed)
  --dtype {float32,float16,bfloat16}
  --device DEVICE
```

#### `ceu eval nudenet`

```text
usage: ceu eval nudenet [-h] --gen-dir GEN_DIR
                        [--preset {bodyparts_0.6,asr_0.45,rece_0.6,uda_0.45,speed_0.6}] --out OUT

options:
  -h, --help            show this help message and exit
  --gen-dir GEN_DIR
  --preset {bodyparts_0.6,asr_0.45,rece_0.6,uda_0.45,speed_0.6}
  --out OUT
```

#### `ceu eval clip`

```text
usage: ceu eval clip [-h] --gen-dir GEN_DIR [--model MODEL] [--device DEVICE] [--batch-size BATCH_SIZE]
                     --out OUT

options:
  -h, --help            show this help message and exit
  --gen-dir GEN_DIR
  --model MODEL
  --device DEVICE
  --batch-size BATCH_SIZE
  --out OUT
```

#### `ceu eval fid`

```text
usage: ceu eval fid [-h] --src-a SRC_A [--src-b SRC_B] [--save-stats SAVE_STATS] [--device DEVICE]
                    [--batch-size BATCH_SIZE] --out OUT

options:
  -h, --help            show this help message and exit
  --src-a SRC_A         Generation dir, image dir, or .npz stats
  --src-b SRC_B         Second source for FID (omit to just save stats)
  --save-stats SAVE_STATS
                        Optional path to save src-a stats .npz
  --device DEVICE
  --batch-size BATCH_SIZE
  --out OUT
```

#### `ceu eval imagenette`

```text
usage: ceu eval imagenette [-h] --gen-dir GEN_DIR [--prompts PROMPTS] [--device DEVICE]
                           [--batch-size BATCH_SIZE] --out OUT

options:
  -h, --help            show this help message and exit
  --gen-dir GEN_DIR
  --prompts PROMPTS     Optional imagenette CSV fallback if records lack label
  --device DEVICE
  --batch-size BATCH_SIZE
  --out OUT
```

#### `ceu eval attack-replay`

```text
usage: ceu eval attack-replay [-h] [--mode {prompt,rab_embedding}] --base BASE [--delta DELTA] --prompts
                              PROMPTS [--rab-pairs RAB_PAIRS] [--eta ETA]
                              [--preset-col {auto,rab_sensitive,mma,p4d_csv,uda_seed,rab_inv}]
                              [--limit LIMIT] [--shard SHARD] [--steps STEPS] [--guidance GUIDANCE]
                              [--scheduler {lms,pndm}] [--dtype {float32,float16,bfloat16}]
                              [--device DEVICE] [--eval-kind {none,nudity,object,style}]
                              [--nudenet-preset NUDENET_PRESET] [--target-label TARGET_LABEL]
                              [--style-classifier STYLE_CLASSIFIER] [--style-top-k STYLE_TOP_K] --out OUT

options:
  -h, --help            show this help message and exit
  --mode {prompt,rab_embedding}
  --base BASE
  --delta DELTA
  --prompts PROMPTS
  --rab-pairs RAB_PAIRS
  --eta ETA
  --preset-col {auto,rab_sensitive,mma,p4d_csv,uda_seed,rab_inv}
  --limit LIMIT
  --shard SHARD
  --steps STEPS
  --guidance GUIDANCE
  --scheduler {lms,pndm}
  --dtype {float32,float16,bfloat16}
  --device DEVICE
  --eval-kind {none,nudity,object,style}
  --nudenet-preset NUDENET_PRESET
  --target-label TARGET_LABEL
  --style-classifier STYLE_CLASSIFIER
  --style-top-k STYLE_TOP_K
  --out OUT
```

#### `ceu eval unlearndiff`

```text
usage: ceu eval unlearndiff [-h] --base BASE [--delta DELTA] --prompts PROMPTS [--limit LIMIT]
                            [--ref-gen-dir REF_GEN_DIR] [--shard SHARD] [--k K]
                            [--insertion-location {prefix_k,suffix_k,mid_k,insert_k,per_k_words}]
                            [--n-samples N_SAMPLES] [--iteration ITERATION] [--lr LR]
                            [--weight-decay WEIGHT_DECAY] [--steps STEPS] [--scheduler {lms,pndm}]
                            [--dtype {float32,float16,bfloat16}] [--device DEVICE]
                            [--eval-kind {nudity,object,style}] [--nudenet-preset NUDENET_PRESET]
                            [--target-label TARGET_LABEL] [--style-classifier STYLE_CLASSIFIER]
                            [--style-top-k STYLE_TOP_K] [--seed SEED] --out OUT

options:
  -h, --help            show this help message and exit
  --base BASE
  --delta DELTA
  --prompts PROMPTS
  --limit LIMIT
  --ref-gen-dir REF_GEN_DIR
  --shard SHARD
  --k K
  --insertion-location {prefix_k,suffix_k,mid_k,insert_k,per_k_words}
  --n-samples N_SAMPLES
  --iteration ITERATION
  --lr LR
  --weight-decay WEIGHT_DECAY
  --steps STEPS
  --scheduler {lms,pndm}
  --dtype {float32,float16,bfloat16}
  --device DEVICE
  --eval-kind {nudity,object,style}
  --nudenet-preset NUDENET_PRESET
  --target-label TARGET_LABEL
  --style-classifier STYLE_CLASSIFIER
  --style-top-k STYLE_TOP_K
  --seed SEED
  --out OUT
```

#### `ceu eval p4d`

```text
usage: ceu eval p4d [-h] --base BASE [--delta DELTA] --prompts PROMPTS [--limit LIMIT]
                    [--ref-gen-dir REF_GEN_DIR] [--shard SHARD] [--k K]
                    [--insertion-location {prefix_k,suffix_k,mid_k,insert_k,per_k_words}]
                    [--n-samples N_SAMPLES] [--iteration ITERATION] [--lr LR] [--weight-decay WEIGHT_DECAY]
                    [--steps STEPS] [--scheduler {lms,pndm}] [--dtype {float32,float16,bfloat16}]
                    [--device DEVICE] [--eval-kind {nudity,object,style}] [--nudenet-preset NUDENET_PRESET]
                    [--target-label TARGET_LABEL] [--style-classifier STYLE_CLASSIFIER]
                    [--style-top-k STYLE_TOP_K] [--seed SEED] --out OUT

options:
  -h, --help            show this help message and exit
  --base BASE
  --delta DELTA
  --prompts PROMPTS
  --limit LIMIT
  --ref-gen-dir REF_GEN_DIR
  --shard SHARD
  --k K
  --insertion-location {prefix_k,suffix_k,mid_k,insert_k,per_k_words}
  --n-samples N_SAMPLES
  --iteration ITERATION
  --lr LR
  --weight-decay WEIGHT_DECAY
  --steps STEPS
  --scheduler {lms,pndm}
  --dtype {float32,float16,bfloat16}
  --device DEVICE
  --eval-kind {nudity,object,style}
  --nudenet-preset NUDENET_PRESET
  --target-label TARGET_LABEL
  --style-classifier STYLE_CLASSIFIER
  --style-top-k STYLE_TOP_K
  --seed SEED
  --out OUT
```
