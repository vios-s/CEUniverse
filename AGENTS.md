# Notes for coding agents

CEUniverse runs concept-erasure methods for diffusion models through one interface. Read
[docs/architecture.md](docs/architecture.md) for the design and [docs/adding_a_method.md](docs/adding_a_method.md)
before changing a method.

## Layout

- `src/ceu/methods/<id>.py`: one module per method, with `CAPS`, `HParams` and `run`, plus `attach` for
  methods that act at inference time. Non-commercial ports live in `src/ceu/methods_nc/`.
- `methods/<id>.yaml` and `src/ceu/data/methods/<id>.yaml`: the method manifest. The two copies must be
  identical; a test checks this.
- `src/ceu/backbones/`: SD1.x/2.x, SDXL and FLUX wrappers, plus a tiny CPU model for tests.
- `src/ceu/bench/`: `ceu bench`, with the paper-setting tasks of each method in `specs.py`.
- `src/ceu/eval/`: image generation, metrics (NudeNet, CLIP, FID, classifiers) and attacks.
- `tests/reference/`: the authors' functions retyped as test oracles. Never import upstream code at runtime.

## Commands

```bash
pip install -e ".[dev]"
pytest -q                            # CPU only, about 20 minutes; add a file path for one method
ceu registry list                    # every method as JSON
ceu run configs/uce_sd14_vangogh.json
ceu bench --list                     # methods and their benchmark tasks
```

## Rules

- `HParams` forbids unknown fields. Keep defaults equal to the paper or the authors' code, and say where
  each value comes from.
- A method must work in float16 after reloading (`load_eval_backbone` loads it that way). Cast results back
  to the input dtype.
- Results are reported as they are. If a method misses the paper's numbers, write that in `docs/repro/<id>.md`
  and the README instead of tuning against the test set.
- Every port needs a row in `THIRD_PARTY.md` with the upstream repository, commit and licence.
- After changing a public function, `RunSpec` or a method's `HParams`, run `python scripts/make_api_docs.py`;
  a test fails while `docs/api.md` or `docs/method-settings.md` is out of date.
- Do not commit model weights, generated images, `outputs/` or local paths.

## Skills

- [.claude/skills/ceu-run](.claude/skills/ceu-run/SKILL.md): erase a concept and evaluate the result.
- [.claude/skills/ceu-add-method](.claude/skills/ceu-add-method/SKILL.md): port a new method from its paper and code.
