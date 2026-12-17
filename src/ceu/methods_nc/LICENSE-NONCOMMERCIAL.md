# Non-Commercial Research License Notice (`src/ceu/methods_nc/`)

Modules inside `src/ceu/methods_nc/` are isolated from the MIT-licensed CEUniverse
core because they adapt, or include material matching, upstream code released under
non-commercial research terms:

1. **`src/ceu/methods_nc/mace.py`** (`methods/mace.yaml`)
   - Upstream: `https://github.com/Shilin-LU/MACE` (Lu et al., CVPR 2024, `arXiv:2403.06135`)
   - License: **NTUITIVE Dual License Agreement** (Nanyang Technological University — Non-Commercial Use Only), [full text](https://github.com/Shilin-LU/MACE/blob/main/LICENSE).

2. **`src/ceu/methods_nc/ant.py`** (`methods/ant.yaml`)
   - Upstream: `https://github.com/lileyang1210/ANT` (Li et al., ACM MM 2025)
   - License: **NTUITIVE Dual License Agreement**, same text as MACE, [full text](https://github.com/lileyang1210/ANT/blob/main/LICENSE).

3. **`src/ceu/methods_nc/trce_stage1.py`, `trce_stage2.py`** (`methods/trce_stage1.yaml`, `methods/trce_stage2.yaml`)
   - Upstream: `https://github.com/ddgoodgood/TRCE` (Chen et al., ICCV 2025, `arXiv:2503.07389`), **no licence stated**.
   - The solvers are reimplemented from the paper. The 61 prompt templates in `trce_stage1.py` match those in
     MACE, so they are treated as covered by MACE's non-commercial licence. Stage 2 runs Stage 1 by default.
   - TRCE's authors have granted no licence; placing the code here does not grant one on their behalf.

## Commercial Restriction & Runtime Isolation

- `mace`, `ant`, `trce_stage1` and `trce_stage2` may not be used for commercial purposes without separate
  written permission from the original copyright holders.
- Set `CEU_DISABLE_NC=1` in your environment to block `ceu.registry.get_method_module`
  from loading any module in `ceu.methods_nc` (raising `PermissionError`), or delete
  `src/ceu/methods_nc/` directly while retaining all 43 core methods (`src/ceu/methods/`).
