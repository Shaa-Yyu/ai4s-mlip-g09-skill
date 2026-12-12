<div align="center">

# AI4S-MLIP × Gaussian Linkage Skill

**Bridge local GPU Machine Learning Interatomic Potentials (`MACE-OFF23` / `MACE-MP-0` / `CHGNet`) with `Gaussian 09W / 16` in 4 production workflows — usable both as an AI Agent Skill and as standalone CLI scripts.**

English | [简体中文](./README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MACE](https://img.shields.io/badge/MLIP-MACE--OFF23%20%7C%20MACE--MP--0%20%7C%20CHGNet-00A86B.svg)](https://github.com/ACEsuit/mace)
[![Gaussian](https://img.shields.io/badge/QC-Gaussian%2009W%20%7C%2016-F59E0B.svg)](#)

</div>

---

## Why This Project?

Computational chemistry workflows often face a sharp trade-off:
- **MLIPs (`MACE`, `CHGNet`)** run in milliseconds on consumer GPUs with near-$O(N)$ scaling, excelling at conformer sampling, explicit solvation cluster relaxation, and MD — but lack explicit electronic wavefunctions, net charge/spin state handling, implicit solvation (`SCRF`), NMR, and TD-DFT.
- **Gaussian (`G09W` / `G16`)** delivers accurate quantum chemistry, thermochemistry, and spectra — but suffers from $O(N^3\text{–}N^4)$ scaling, slow convergence from poor initial geometries, `FormBX` breakdowns on floppy clusters, and strict 32-bit `%mem <= 1500MB` limits on Windows G09W.

This repository packages a **4-mode bidirectional bridge** as a drop-in **AI Agent Skill** (compatible with Antigravity / SKILL.md agent ecosystems) and **standalone Python CLI toolkit**.

```mermaid
flowchart LR
    A["SMILES / XYZ / CIF / MOL"] --> B["Mode A: GPU MLIP Pre-Opt<br/>(MACE-OFF23 / MACE-MP-0 / CHGNet)"]
    A --> C["Mode B: RDKit ETKDGv3<br/>Multi-Conformer Screen + RMSD Dedup"]
    B --> D["Validated Gaussian .gjf<br/>(32-bit Guard + Auto-Heal FormBX)"]
    C --> D
    D --> E["Gaussian 09W / 16<br/>Opt+Freq / Force / NMR / TD-DFT"]
    E -->|"Mode C: Force Logs -> eV / eV·Å⁻¹"| F["dataset.extxyz<br/>(REF_energy / REF_forces)"]
    F --> G["mace_run_train<br/>Fine-Tuned Domain MLIP"]
    E <-->|"Mode D: External Protocol<br/>(Hartree / Bohr + Num. Hessian)"| B
```

---

## Key Features

- **4 End-to-End Linkage Modes**:
  1. **Mode A (`mlip_preopt_to_g09.py`)** — SMILES or `.xyz`/`.mol`/`.cif` → GPU MLIP relaxation → pre-flight validated `.gjf` → optional Gaussian execution, `FormBX` Cartesian auto-recovery, and `formchk` conversion.
  2. **Mode B (`conformer_screen_to_g09.py`)** — RDKit ETKDGv3 conformer generation → GPU batch relaxation → energy + Kabsch heavy-atom RMSD deduplication → Top-K `.gjf` files, CSV/JSON ranking, and batch runner script.
  3. **Mode C (`g09_logs_to_extxyz.py`)** — Parse verified Gaussian `Force` / `Opt` logs → automatic Hartree/Bohr → eV/Å unit conversion + force outlier filtering → `.extxyz` (`REF_energy` / `REF_forces`) with train/valid split ready for `mace_run_train`.
  4. **Mode D (`g09_external_mace.py` + `.cmd`/`.sh`)** — Full Gaussian `External` protocol adapter (energy, `-force` gradient, and central finite-difference Cartesian Hessian for `derivs == 2`), letting Gaussian's Berny optimizer / `Opt=TS` / `IRC` run directly on GPU MACE.
- **Smart Model Auto-Selection (`--model auto`)**:
  - Neutral organic molecules & H-bond/water clusters (`{H, C, N, O, F, P, S, Cl, Br, I}`) → **`MACE-OFF23` (medium)** (trained on ωB97M-D3(BJ)/def2-TZVPPD).
  - Li-ion solvation shells, metals, and inorganic crystals → automatic fallback to **`MACE-MP-0`** or **`CHGNet`**.
  - Custom fine-tuned `.model` checkpoints supported across all 4 modes.
- **Built-In Safety Guardrails**:
  - Automatic cache isolation under `AI4S_ROOT` (prevents polluting system home/C: drive).
  - Pre-flight Gaussian validation: charge/spin electron parity check, automatic `Int=UltraFine` for DFT in G09, trailing blank lines, and 32-bit G09W `%mem <= 1500MB` protection (set `G09_32BIT=0` for 64-bit G09/G16).

---

## Repository Structure

```text
ai4s-mlip-g09-skill/
├── README.md                                  # English documentation
├── README_zh.md                               # Chinese documentation
├── GITHUB_ABOUT.md                            # Repo description, topics & release notes
├── LICENSE                                    # MIT License
└── skills/
    └── ai4s-mlip-g09-local/                   # Drop-in Agent Skill directory
        ├── SKILL.md                           # Main Agent Skill specification
        ├── scripts/
        │   ├── _common.py                     # Shared env, MLIP loader & Gaussian helpers
        │   ├── mlip_preopt_to_g09.py          # Mode A: Pre-opt -> Gaussian
        │   ├── conformer_screen_to_g09.py     # Mode B: Conformer screening -> Top-K .gjf
        │   ├── g09_logs_to_extxyz.py          # Mode C: Gaussian logs -> MACE .extxyz
        │   ├── g09_external_mace.py           # Mode D: Gaussian External adapter
        │   ├── g09_external_mace.cmd          # Mode D: Windows External wrapper
        │   └── g09_external_mace.sh           # Mode D: Linux/macOS External wrapper
        ├── resources/templates/
        │   ├── g09_force_label.gjf
        │   ├── g09_external_ts.gjf
        │   └── mace_finetune_args.json
        └── references/
            ├── 01_local_env_and_models.md
            ├── 02_linkage_workflows.md
            ├── 03_mace_finetune_guide.md
            └── 04_troubleshooting.md
```

---

## Installation

### 1. Install as an AI Agent Skill (Antigravity / SKILL.md compatible)

Copy `skills/ai4s-mlip-g09-local/` into your global or workspace skills directory:

- **Global (recommended, works across all workspaces)**:
  - Windows: `%USERPROFILE%\.gemini\config\skills\ai4s-mlip-g09-local\`
  - Linux/macOS: `~/.gemini/config/skills/ai4s-mlip-g09-local/`
- **Workspace-scoped**:
  - `<your-workspace>/.agents/skills/ai4s-mlip-g09-local/`

### 2. Python MLIP Environment Setup

```bash
# Python 3.11 + CUDA PyTorch + MLIP stack (uv recommended)
uv venv .venv --python 3.11
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv ase pymatgen rdkit mace-torch chgnet
```

### 3. Configure Environment Variables

```powershell
# Windows PowerShell example (adjust to your installation paths)
$env:AI4S_ROOT    = "D:\Professional\AI4S-MLIP"       # Optional: redirects caches & locates .venv
$env:GAUSS_EXEDIR = "D:\Professional\Gaussian\G09W"   # Directory containing g09.exe / g16
$env:GAUSS_SCRDIR = "D:\Professional\Gaussian\Scratch"
# Set $env:G09_32BIT = "0" if using 64-bit Gaussian 09/16
```

---

## Quick Start (4 Modes)

Let `$PY` point to your MLIP venv Python and `$SK` to `skills/ai4s-mlip-g09-local/scripts`:

### Mode A — MLIP Pre-Optimization → Gaussian DFT
```powershell
& $PY "$SK\mlip_preopt_to_g09.py" `
  --smiles "C1COC(=O)O1" --name ec --outdir .\ec_job --model auto --fmax 0.02 `
  --route "#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq" `
  --charge 0 --mult 1 --nproc 4 --mem 1GB --run-g09 --auto-heal --formchk
```

### Mode B — Multi-Conformer MLIP Screening → Top-K Gaussian Queue
```powershell
& $PY "$SK\conformer_screen_to_g09.py" `
  --smiles "CCCCO" --name butanol --outdir .\butanol_confs `
  --n-confs 30 --top-k 5 --model mace-off-medium `
  --route "#p B3LYP/6-311G(d,p) em=gd3bj Int=UltraFine Opt Freq"
```

### Mode C — Gaussian Force Logs → `.extxyz` for MACE Fine-Tuning
```powershell
& $PY "$SK\g09_logs_to_extxyz.py" `
  --inputs ".\dft_logs\*.log" --output .\dataset.extxyz --split-valid 0.15 --max-force 20.0
```
See [references/03_mace_finetune_guide.md](./skills/ai4s-mlip-g09-local/references/03_mace_finetune_guide.md) for the 8 GB VRAM-safe `mace_run_train` command.

### Mode D — Gaussian `External` Driven by Local GPU MACE
In your `.gjf` route card:
```text
#p External="<path-to-scripts>\g09_external_mace.cmd" Opt=(NoMicro,MaxCycle=100)
```
- Override model via `MACE_EXT_MODEL` (`auto` | `mace-off-medium` | `mace-mp-small` | `chgnet` | `/path/to/custom.model`).
- For TS search, use `Opt=(TS,CalcFC,NoEigenTest,NoMicro)` (central finite-difference Cartesian Hessian is computed automatically when `derivs == 2`).

---

## Model Selection & Physics Boundaries

| Model | Elements | Reference DFT | Recommended Scope |
|---|---|---|---|
| `mace-off-medium` | `H, C, N, O, F, P, S, Cl, Br, I` | ωB97M-D3(BJ)/def2-TZVPPD | Neutral organic molecules, solvents, H-bond/water clusters |
| `mace-mp-small` | 89 elements (H–Pu) | PBE / PBE+U (MPtrj) | Li-ion solvation shells, metals, inorganic crystals |
| `chgnet` | 89 elements (MPtrj) | PBE / PBE+U + magmoms | Battery electrodes & inorganic solid electrolytes |

> **Important**: Pretrained MLIPs do not explicitly model net charge, spin multiplicity, or implicit solvents (`SCRF`). For charged ions (e.g., `Li+(EC)4`), radicals, or solvation free energies, use MLIP strictly for **initial geometry relaxation**, then run final DFT in Gaussian.

---

## License & Third-Party Acknowledgments

- The scripts, templates, and skill documentation in this repository are licensed under the **[MIT License](./LICENSE)**.
- Third-party tools and pretrained models retain their own licenses and citation requirements:
  - **MACE / MACE-MP-0** (MIT) & **MACE-OFF23** (Academic Software License — non-commercial academic use; Kovács et al., *arXiv:2312.15211*)
  - **CHGNet** (BSD-3; Deng et al., *Nature Machine Intelligence* 2023)
  - **ASE**, **RDKit**, **pymatgen** (open-source)
  - **Gaussian 09W / 16** (proprietary commercial software; users must hold a valid license)
