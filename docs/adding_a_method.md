# Adding Your Own Method

A CEUniverse method is any Python module (or object) with three names. It can live in your own
package; you do not need to fork CEUniverse.

```python
# my_pkg/my_eraser.py
from pydantic import BaseModel

CAPS = {"multi_erase": True, "preserve": False, "anchor": False}  # RunSpec fields you accept
FAMILIES = {"sd_unet"}                      # optional; also "sdxl_unet", "flux_mmdit"
PRESETS = {"strong": {"scale": 0.0}}        # optional; selected with RunSpec "preset"


class HParams(BaseModel):
    scale: float = 0.5


def run(backbone, spec, hparams, log):
    params = backbone.parameters("text_kv")  # {full_name: Parameter}
    for p in params.values():
        p.data.mul_(hparams.scale)
    return {"edited": list(params), "metrics": {"n": len(params)}}
```

Register it in your package's `pyproject.toml`, then `pip install` your package:

```toml
[project.entry-points."ceu.methods"]
my_eraser = "my_pkg.my_eraser"
```

`ceu registry list` now shows it under `plugins`, and `ceu run spec.json` accepts
`"method": "my_eraser"`. Built-in method names cannot be overridden. For quick experiments without
packaging, call `ceu.runner.run(spec, method_module=my_module)`.

If `FAMILIES` is omitted the runner does not check the backbone, so set it whenever your method
relies on one architecture. Prefer the `Backbone` interface (`src/ceu/backbones/base.py`) over
`backbone.unet` / `backbone.transformer` if you want it to work on more than one.

## What `run` returns

| Keys | Use when | Reload |
|---|---|---|
| `edited`: list of parameter names | You changed weights in place | Automatic |
| `edited: []`, `hook_config`, `hook_tensors` | You act at inference time | Needs `attach` |
| `edited: []`, `lora_state_dict`, `lora_config` | You keep an unmerged adapter | Needs `attach` |

`hook_config` / `lora_config` must be JSON-serialisable. Returning both `edited` names and a
`hook_config` is allowed; both are restored. An adapter returned next to `edited` names is only kept for
reference and is not attached on reload, so merge it into the weights first.

Use `spec.single_anchor()` if your method maps every erased concept to the same anchor. It raises when the
user gives several, instead of ignoring all but the first.

For the last two rows, define how to put the saved state back on a fresh backbone:

```python
def attach(backbone, cfg, tensors):
    """cfg: your saved config. tensors: your saved tensors, on CPU."""
```

`ceu eval ... --delta <run_dir>` and `load_eval_backbone` then work as for built-in methods.
`tests/test_plugins.py` contains a complete working example.

## Adding a built-in method

Put the module in `src/ceu/methods/`, and add the same manifest to `methods/<id>.yaml` and
`src/ceu/data/methods/<id>.yaml` (template: `methods/_example.yaml`). The manifest's `backbones`
entries marked `primary` or `supported` replace `FAMILIES`.

A built-in method needs:

- public code from the authors, with the repository and commit in the manifest's `original` block and a row in `THIRD_PARTY.md`.
  Check that its licence allows the port, or ask the authors;
- a test that compares your implementation with the authors' code on a tiny model (see `tests/reference/`);
- a page in `docs/repro/` with the paper's numbers next to yours on the paper's own base model. Report shortfalls as they are.

Without public code, publish the method as a plugin instead.
