# MLIP ↔ Gaussian Linkage Workflows & Physics Boundaries

## 1. Exact Physical Unit Conversions

| Quantity | ASE / MLIP Unit | Gaussian Unit | Conversion Factor |
|---|---|---|---|
| Length | `Å` | `Bohr` | `1 Bohr = 0.529177210903 Å` |
| Energy | `eV` | `Hartree` | `1 Hartree = 27.211386245988 eV` |
| Force ($\mathbf{F} = -\nabla E$) | `eV/Å` | `Hartree/Bohr` | `1 Hartree/Bohr = 51.422067476326 eV/Å` |
| Gradient ($\mathbf{g} = +\nabla E = -\mathbf{F}$) | `eV/Å` | `Hartree/Bohr` | **Sign flip**: Gaussian `External` expects **gradient** (`-forces`), whereas Gaussian `Forces (Hartrees/Bohr)` logs report **forces** (`-gradient`) |

## 2. Mode-by-Mode Best Practices

### Mode A: Pre-Optimization → Gaussian DFT
1. **Target `fmax`**:
   - Rigid small/medium molecules: `fmax = 0.02 eV/Å`, `float64`.
   - Large explicit solvation clusters (50–150 atoms): `fmax = 0.03–0.05 eV/Å` with `LBFGS` or `FIRE` (up to 600 steps) to eliminate steric clashes without wasting time chasing flat H-bond modes.
2. **Gaussian Route Recommendations**:
   - Minimum optimization + thermochemistry: `#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq`
   - Large clusters on 32-bit G09W: start with `6-31G(d)` or `Def2SVP`, `%mem=1GB`, `%nprocshared=4`; if `FormBX` fails on loose solvent shells, `--auto-heal` retries with `Opt=(Cartesian,MaxCycle=200)`.
   - Charged/radical species (e.g., `Li+(EC)4`, radicals): pre-relax geometry with `mace-mp-small`, then set exact `--charge` and `--mult` in `.gjf` for DFT.

### Mode B: Conformer Screening → Top-K Gaussian
1. Generate `20–100` RDKit ETKDGv3 conformers (~10× rotatable bonds, capped at 100).
2. Relax all conformers on GPU with `mace-off-medium` (or `mace-off-small` for > 50 conformers).
3. Deduplicate using both energy tolerance (`--energy-tol 0.005` eV ≈ 0.12 kcal/mol) and aligned heavy-atom Kabsch RMSD (`--rmsd-tol 0.25` Å).
4. Filter within `--window-ev 0.25` (≈ 5.8 kcal/mol) and emit Top-K `.gjf` files plus a ready-to-run batch queue script.

### Mode C: Gaussian Force Labeling → MACE Fine-Tuning
1. Always include `Force` (or `Opt`) in the Gaussian route card so Gaussian prints the `Forces (Hartrees/Bohr)` table.
2. Keep DFT level (`functional / basis / dispersion / SCRF`) **100% identical** across all frames in one training dataset.
3. Filter out SCF-failed or extreme-force frames (`|F|max > 20 eV/Å`) via `g09_logs_to_extxyz.py --max-force 20.0`.

### Mode D: Gaussian `External` Protocol Details
Gaussian invokes the external command with 6 positional arguments:
`wrapper <layer> <InputFile> <OutputFile> <MsgFile> <FChkFile> <MatElFile>`

- **InputFile format**:
  - Line 1: `atoms  derivs  charge  spin` (`derivs` = 0 energy, 1 energy+gradient, 2 energy+gradient+Hessian)
  - Next `atoms` lines: `atomic_number  x_bohr  y_bohr  z_bohr  mm_charge`
- **OutputFile format** (Fortran `20.12E`):
  - Line 1: `energy(Hartree)  dipole_x  dipole_y  dipole_z` (4 floats)
  - If `derivs >= 1`: `atoms` lines of `gx  gy  gz` (**gradient** = `-force` in Hartree/Bohr, 3 floats/line)
  - If `derivs >= 2`: polarizability (2 lines × 3 floats), dipole derivatives (`3*atoms` lines × 3 floats), and lower-triangular Cartesian Hessian (`(3N*(3N+1))/2` values, 3/line, in Hartree/Bohr²).
- **Recommended Gaussian keywords**:
  - Optimization: `#p External="<path>\g09_external_mace.cmd" Opt=(NoMicro,MaxCycle=100)`
  - Transition State: `#p External="<path>\g09_external_mace.cmd" Opt=(TS,CalcFC,NoEigenTest,NoMicro)` (computes numerical Hessian when `derivs == 2`).
