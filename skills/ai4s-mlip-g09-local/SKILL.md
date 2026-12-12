---
name: ai4s-mlip-g09-local
description: >-
  Run local GPU machine-learning interatomic potentials (MACE-MP-0, MACE-OFF23,
  CHGNet, ASE, pymatgen, RDKit) and integrate them with Gaussian 09W / Gaussian
  16. Use whenever the user asks to pre-optimize molecules/clusters/crystals on
  GPU before Gaussian DFT, run multi-conformer MLIP screening to Gaussian,
  convert Gaussian Force logs to .extxyz for MACE fine-tuning, accelerate
  Gaussian Opt/TS/IRC via External=MACE, or run standalone MLIP scripts.
---

# AI4S-MLIP & Gaussian Linkage Skill

Portable workflow for combining a local GPU MLIP Python stack (MACE-OFF23, MACE-MP-0, CHGNet, ASE, RDKit, pymatgen) with Gaussian 09W / 16 across 4 production modes, with environment-variable-driven paths and strict pre-flight validation.

## Environment Configuration

Configure these environment variables once (or pass paths explicitly):

- `AI4S_ROOT` — Root directory of your MLIP environment (e.g., `D:\Professional\AI4S-MLIP` or `~/ai4s-mlip`). Caches (`XDG_CACHE_HOME`, `TORCH_HOME`, `HF_HOME`, `TEMP`/`TMP`) are automatically redirected under `%AI4S_ROOT%\cache` and `%AI4S_ROOT%\tmp` before importing `torch`/`mace`/`chgnet`.
- `GAUSS_EXEDIR` — Directory containing `g09.exe` / `g16` and `formchk` (e.g., `D:\Professional\Gaussian\G09W` or `/opt/g16`).
- `GAUSS_SCRDIR` — Scratch directory for Gaussian `.rwf`/`.int` temporary files.
- `G09_32BIT=1` (default on Windows G09W) — Enforces the 32-bit safe memory ceiling (`%mem <= 1500MB`). Set `G09_32BIT=0` for 64-bit Gaussian 09/16 builds.

## Mandatory Guardrails

1. **Interpreter & Cache Isolation**: Always invoke the MLIP virtual environment's Python (`<AI4S_ROOT>\.venv\Scripts\python.exe` on Windows or `<AI4S_ROOT>/.venv/bin/python` on Linux/macOS) and inject `XDG_CACHE_HOME` / `TORCH_HOME` before importing `torch`/`mace`.
2. **Model Domain Selection**:
   - Neutral organic molecules & H-bond/water clusters (`{H, C, N, O, F, P, S, Cl, Br, I}`): use `mace-off-medium` (`float64` for optimization).
   - Systems containing Li, metals, or periodic inorganic crystals: use `mace-mp-small` or `chgnet`.
   - Charged ions, radicals (`mult > 1`), and implicit solvents (`SCRF`): use MLIP **only for initial geometry relaxation**, then hand off final electronics/energetics to Gaussian DFT.
3. **Gaussian Input Validation**:
   - On 32-bit Gaussian 09W: never exceed `%mem=1500MB` (default `%mem=1GB`, `%nprocshared=4`).
   - Always include `Int=UltraFine` for DFT in G09 (auto-appended by bundled scripts).
   - Verify charge/multiplicity electron parity and terminate `.gjf` with at least 2 blank lines.
4. **Windows Sandbox Note**: Running legacy 32-bit `g09.exe` / `formchk.exe` inside restricted Windows AppContainer sandboxes may fail with `{Illegal System DLL Relocation}`; execute Gaussian steps outside the sandbox or in a normal terminal.

## 4 Linkage Modes & Executable Helpers

All helper scripts live in `./scripts/` and run with your MLIP venv Python (`$PY`):

### Mode A: MLIP Pre-Optimization → Gaussian DFT Refinement
Use [scripts/mlip_preopt_to_g09.py](./scripts/mlip_preopt_to_g09.py) to relax SMILES or `.xyz`/`.mol`/`.cif` on GPU, write a validated `.gjf`, and optionally execute Gaussian (with `FormBX` Cartesian auto-heal and `formchk`):

```powershell
& $PY .\scripts\mlip_preopt_to_g09.py `
  --smiles "CCO" --name ethanol --model auto --fmax 0.02 `
  --route "#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq" `
  --charge 0 --mult 1 --run-g09 --auto-heal --formchk
```

### Mode B: Multi-Conformer MLIP Screening → Top-K Gaussian Queue
Use [scripts/conformer_screen_to_g09.py](./scripts/conformer_screen_to_g09.py) to generate RDKit ETKDGv3 conformers, relax all on GPU, deduplicate by energy + aligned heavy-atom RMSD, and emit Top-K `.gjf` files + batch queue:

```powershell
& $PY .\scripts\conformer_screen_to_g09.py `
  --smiles "CCCCO" --name butanol --n-confs 30 --top-k 5 --model mace-off-medium `
  --route "#p B3LYP/6-311G(d,p) em=gd3bj Int=UltraFine Opt Freq"
```

### Mode C: Gaussian DFT Force Logs → `.extxyz` Dataset → MACE Fine-Tuning
Use [scripts/g09_logs_to_extxyz.py](./scripts/g09_logs_to_extxyz.py) to parse verified Gaussian `Force` / `Opt` logs (auto-converting Hartree/Bohr → eV/Å) into MACE `.extxyz` (`REF_energy` / `REF_forces`):

```powershell
& $PY .\scripts\g09_logs_to_extxyz.py `
  --inputs "dft_frames\*.log" --output dataset.extxyz --split-valid 0.15 --max-force 20.0
```
Then fine-tune with `mace_run_train` following [references/03_mace_finetune_guide.md](./references/03_mace_finetune_guide.md).

### Mode D: Gaussian `External` → Local GPU MACE (Fast Berny Opt / TS / IRC)
Point a Gaussian `.gjf` route card at [scripts/g09_external_mace.cmd](./scripts/g09_external_mace.cmd) (Windows) or [scripts/g09_external_mace.py](./scripts/g09_external_mace.py) (Linux/macOS) to drive Gaussian's Berny optimizer / `Opt=TS` / `IRC` with GPU MACE energies, gradients, and finite-difference Hessians:

```text
#p External="<SKILL_DIR>\scripts\g09_external_mace.cmd" Opt=(NoMicro,MaxCycle=100)
```
Control the backend model via `MACE_EXT_MODEL` (`auto` | `mace-off-medium` | `mace-mp-small` | `chgnet` | `/path/to/custom.model`).

## Verification Checklist

- **MLIP step**: Confirm converged `fmax <= 0.05` eV/Å and cached weights loaded cleanly.
- **Gaussian step**: Confirm `Normal termination`, all 4 Opt convergence criteria `YES`, `0` imaginary frequencies for minima (`1` for TS).
- **Dataset step**: Confirm `skipped_count == 0`, finite `REF_energy` (eV) and `REF_forces` (eV/Å) in `.extxyz`.

## Progressive Reference Index

- [references/01_local_env_and_models.md](./references/01_local_env_and_models.md) — Environment setup, `uv` package installation, and MACE-OFF23 / MACE-MP-0 / CHGNet selection guide.
- [references/02_linkage_workflows.md](./references/02_linkage_workflows.md) — Unit conversions, solvation cluster tips, and Gaussian `External` I/O protocol details.
- [references/03_mace_finetune_guide.md](./references/03_mace_finetune_guide.md) — Fine-tuning MACE on consumer GPUs (8 GB VRAM safe) from Gaussian `.extxyz`.
- [references/04_troubleshooting.md](./references/04_troubleshooting.md) — Common fixes for cache leaks, 32-bit G09W limits, `FormBX`, sandbox DLL relocation, and CUDA VRAM.
- [resources/templates/](./resources/templates/) — Ready-to-use `.gjf` and MACE fine-tuning templates.
