# Method Registry (`methods/*.yaml`)

Each `<method_id>.yaml` manifest is validated against `ceu.spec.MethodEntry` (`extra="forbid"`).
Files prefixed with `_` (such as `_example.yaml`) are ignored by `load_registry()`.

Required fields:
- `id`: must match the YAML file stem (`<id>.yaml`) and module name under `ceu.methods.<id>` or `ceu.methods_nc.<id>`.
- `name`: human-readable method name.
- `paper`: `{arxiv, venue, tables_used}`.
- `family`: `"closed_form" | "finetune" | "text_encoder" | "gated_adapter" | "inference_hook"`.
- `mechanism`: short description of what is edited/trained.
- `backbones`: map of backbone ID to support status (`"primary"`, `"supported"`, `"planned"`, `"unsupported"`). `"planned"` means the authors' code supports it but CEUniverse does not yet.
- `accepts`: `{multi_erase: bool, preserve: bool, anchor: bool}`.
- `output_kind`: `"delta" | "lora" | "text_encoder" | "hook_config"`.
- `hparam_defaults`: default hyperparameter dictionary.
- `presets`: named paper presets (`{preset_name: {hparams...}}`).
- `original`: `{code_url, commit, licence, checkpoints}`.
- `ported_from`: list of references matching `THIRD_PARTY.md`.
- `cost_card`: measured GPU-hours / VRAM populated from `DONE.json` runs.
- `status`: `"planned" | "implemented" | "selftest-pass" | "equivalence-pass" | "repro-pass" | "repro-fail"`.
