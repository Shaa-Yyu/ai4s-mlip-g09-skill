# Local Environment & MLIP Model Selection Guide

## 1. Environment Variables

Set these environment variables so scripts locate your MLIP Python stack and Gaussian installation cleanly without hardcoded paths:

| Variable | Example (Windows) | Example (Linux) | Purpose |
|---|---|---|---|
| `AI4S_ROOT` | `D:\Professional\AI4S-MLIP` | `~/ai4s-mlip` | Root containing `.venv`, `cache/`, `tmp/` |
| `GAUSS_EXEDIR` | `D:\Professional\Gaussian\G09W` | `/opt/g16` | Directory with `g09.exe` / `g16` and `formchk` |
| `GAUSS_SCRDIR` | `D:\Professional\Gaussian\Scratch` | `/tmp/gscr` | Scratch directory for Gaussian `.rwf`/`.int` |
| `G09_32BIT` | `1` (default on Windows G09W) | `0` | Enforces 1500 MB `%mem` safety ceiling for 32-bit G09W |

### Cache Redirection (Set Before `import torch/mace/chgnet`)

All bundled scripts call `setup_ai4s_env()` automatically, redirecting caches under `%AI4S_ROOT%\cache` when `AI4S_ROOT` is set:

```python
import os
root = os.environ.get("AI4S_ROOT")
if root:
    cache = os.path.join(root, "cache")
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(cache, "xdg"))
    os.environ.setdefault("TORCH_HOME", os.path.join(cache, "torch"))
    os.environ.setdefault("HF_HOME", os.path.join(cache, "huggingface"))
    os.environ.setdefault("TEMP", os.path.join(root, "tmp"))
    os.environ.setdefault("TMP", os.path.join(root, "tmp"))
```

### Installing Dependencies with `uv`

```powershell
# Recommended Python 3.11 + CUDA PyTorch + MLIP stack
uv venv .venv --python 3.11
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv ase pymatgen rdkit mace-torch chgnet
```

## 2. Model Selection Matrix

| Model Flag (`--model`) | Pretrained Foundation | Element Coverage | Reference Level | Best Use Cases | License |
|---|---|---|---|---|---|
| `auto` | Auto-selects `mace-off-medium` or `mace-mp-small` | 89 elements | Mixed | Default safe choice: organic → MACE-OFF23, metal/Li → MACE-MP-0 | — |
| `mace-off-medium` | MACE-OFF23 medium (~17.5 MB) | `H, C, N, O, F, P, S, Cl, Br, I` | ωB97M-D3(BJ)/def2-TZVPPD | **Neutral organic molecules, H-bond/water clusters, conformer screening** | ASL (Academic) |
| `mace-off-small` | MACE-OFF23 small | `H, C, N, O, F, P, S, Cl, Br, I` | ωB97M-D3(BJ)/def2-TZVPPD | Fast screening / MD of organic systems | ASL (Academic) |
| `mace-off-large` | MACE-OFF23 large | `H, C, N, O, F, P, S, Cl, Br, I` | ωB97M-D3(BJ)/def2-TZVPPD | Highest organic accuracy (higher VRAM) | ASL (Academic) |
| `mace-mp-small` | MACE-MP-0 small (~31.1 MB) | 89 elements (H–Pu) | PBE / PBE+U (MPtrj) | **Li-ion solvation shells, metal complexes, oxides, periodic crystals** | MIT |
| `mace-mp-medium` | MACE-MP-0 medium | 89 elements (H–Pu) | PBE / PBE+U (MPtrj) | Higher-accuracy general inorganic/periodic pre-opt | MIT |
| `chgnet` | CHGNet 0.3.0 (~4.6 MB) | 89 elements (MPtrj) | PBE / PBE+U + magmoms | Battery cathodes, Li-ion solid electrolytes, periodic crystal relaxation | BSD-3 |
| `/path/to/custom.model` | User fine-tuned MACE | Custom | User DFT | Domain-specific fine-tuned potentials from Mode C | User |

### Precision (`--dtype`) Guideline
- **`float64`**: Recommended for geometry optimization, conformer relaxation, and Gaussian `External` (smooth convergence below `fmax = 0.01 eV/Å`).
- **`float32`**: 2–3× faster with lower VRAM; recommended for MD and MACE fine-tuning on 8 GB consumer GPUs.
