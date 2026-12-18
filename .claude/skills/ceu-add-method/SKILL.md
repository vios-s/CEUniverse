---
name: ceu-add-method
description: Port a published concept-erasure method into CEUniverse. Use when asked to add, implement or reproduce an erasure or unlearning method for diffusion models in this repository.
---

# Add a method to CEUniverse

Built-in methods need public code from the authors. Without it, write a plugin instead
(docs/adding_a_method.md).

1. **Read first.** Read the paper, including the appendix with hyper-parameters, and the authors' code at a
   fixed commit. Note where the code differs from the paper; follow the code and write the difference down.
2. **Find the closest existing method** in `src/ceu/methods/` and copy its structure (for example `esd.py`
   for fine-tuning, `uce.py` for closed form, `casteer.py` for inference hooks). Reuse `src/ceu/ops/`.
3. **Write the module**: `CAPS`, `HParams` with the paper's defaults, `run`, and `attach` if it acts at
   inference time. Use the `Backbone` interface rather than `backbone.unet`, so it can work on SDXL.
4. **Add the manifest** to `methods/<id>.yaml` and `src/ceu/data/methods/<id>.yaml` (identical; template
   `methods/_example.yaml`), and a row to `THIRD_PARTY.md` with repository, commit and licence.
5. **Test against the authors' code.** Retype their key functions into `tests/reference/<id>_reference.py`
   and compare outputs on the tiny model (`tests/test_<id>.py`). Also test that the saved result reloads in
   float16 and changes the image. Writing a reference from your own reading of the paper is not a check.
6. **Benchmark.** Add the paper's tasks and settings to `src/ceu/bench/specs.py`, run `ceu bench` on the
   paper's base model with its sampler and step count, and compare with the paper's table.
7. **Document** in `docs/repro/<id>.md`: paper, upstream commit, what was ported, tests, your numbers next
   to the paper's. If they fall short, say so and what you checked. Update the README counts and tables.

Run `pytest -q tests/test_<id>.py tests/test_registry*.py` before the full suite.
