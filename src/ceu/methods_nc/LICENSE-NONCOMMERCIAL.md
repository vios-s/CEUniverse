# Non-Commercial Research License Notice (`src/ceu/methods_nc/`)

Modules inside `src/ceu/methods_nc/` are isolated from the MIT-licensed CEUniverse
core because they adapt upstream algorithms released under non-commercial academic
research terms:

1. **`src/ceu/methods_nc/mace.py`** (`methods/mace.yaml`)
   - Upstream: `https://github.com/Shilin-LU/MACE` (Lu et al., CVPR 2024, `arXiv:2403.06135`)
   - License: **S-Lab License 1.0** (Nanyang Technological University — Non-Commercial Research Only).

2. **`src/ceu/methods_nc/ant.py`** (`methods/ant.yaml`)
   - Upstream: `https://github.com/lileyang1210/ANT` (Li et al., ACM MM 2025)
   - License: **NTU NTUITIVE Non-Commercial Research Only**.

## Commercial Restriction & Runtime Isolation

- Neither `mace` nor `ant` may be used for commercial purposes without separate
  written permission from the original copyright holders.
- Set `CEU_DISABLE_NC=1` in your environment to block `ceu.registry.get_method_module`
  from loading any module in `ceu.methods_nc` (raising `PermissionError`), or delete
  `src/ceu/methods_nc/` directly while retaining all 45 core methods (`src/ceu/methods/`).
