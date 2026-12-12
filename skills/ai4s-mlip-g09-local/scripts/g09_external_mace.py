#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mode D: Gaussian 09W `External` Protocol Adapter -> Local GPU MACE

Gaussian invokes:
  g09_external_mace.cmd <layer> <InputFile> <OutputFile> <MsgFile> <FChkFile> <MatElFile>

Environment controls:
  MACE_EXT_MODEL  : auto (default) | mace-off-medium | mace-mp-small | chgnet | path/to/custom.model
  MACE_EXT_DEVICE : auto (default) | cuda | cpu
  MACE_EXT_DTYPE  : float64 (default) | float32
  MACE_EXT_H_ANG  : finite-difference step in Angstrom for derivs==2 Hessian (default 0.002)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    BOHR_TO_ANG,
    HARTREE_PER_BOHR_TO_EV_PER_ANG,
    HARTREE_TO_EV,
    load_mlip_calculator,
    setup_ai4s_env,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402


def parse_fortran_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def read_g09_external_input(in_path: Path) -> tuple[Atoms, int, int, int]:
    lines = [ln.strip() for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0].split()
    natoms = int(header[0])
    derivs = int(header[1])
    charge = int(header[2])
    spin = int(header[3])

    numbers = []
    coords_bohr = []
    for i in range(1, 1 + natoms):
        parts = lines[i].split()
        numbers.append(int(parts[0]))
        coords_bohr.append([
            parse_fortran_float(parts[1]),
            parse_fortran_float(parts[2]),
            parse_fortran_float(parts[3]),
        ])
    coords_ang = np.array(coords_bohr, dtype=float) * BOHR_TO_ANG
    return Atoms(numbers=numbers, positions=coords_ang), derivs, charge, spin


def compute_numerical_hessian_ha_bohr2(atoms: Atoms, calc, h_ang: float = 0.002) -> np.ndarray:
    """Central finite-difference Cartesian Hessian (3N x 3N) in Hartree / Bohr^2."""
    natoms = len(atoms)
    ndof = 3 * natoms
    base_pos = atoms.get_positions().copy()
    h_bohr = h_ang / BOHR_TO_ANG
    H = np.zeros((ndof, ndof), dtype=float)

    work = atoms.copy()
    work.calc = calc
    for dof in range(ndof):
        a_idx, c_idx = divmod(dof, 3)

        pos_p = base_pos.copy()
        pos_p[a_idx, c_idx] += h_ang
        work.set_positions(pos_p)
        g_p = (-work.get_forces() / HARTREE_PER_BOHR_TO_EV_PER_ANG).reshape(-1)

        pos_m = base_pos.copy()
        pos_m[a_idx, c_idx] -= h_ang
        work.set_positions(pos_m)
        g_m = (-work.get_forces() / HARTREE_PER_BOHR_TO_EV_PER_ANG).reshape(-1)

        H[:, dof] = (g_p - g_m) / (2.0 * h_bohr)

    return 0.5 * (H + H.T)


def fmt_row(vals: list[float]) -> str:
    return "".join(f"{v:20.12E}" for v in vals)


def write_g09_external_output(
    out_path: Path,
    energy_ha: float,
    grad_ha_bohr: np.ndarray,
    derivs: int,
    hess_ha_bohr2: np.ndarray | None = None,
) -> None:
    lines: list[str] = []
    # Line 1: energy + 3 dipole components (4D20.12)
    lines.append(fmt_row([energy_ha, 0.0, 0.0, 0.0]))

    if derivs >= 1:
        for row in grad_ha_bohr:
            lines.append(fmt_row([float(row[0]), float(row[1]), float(row[2])]))

    if derivs >= 2:
        natoms = len(grad_ha_bohr)
        # Polarizability (6 values -> 2 lines of 3D20.12)
        lines.append(fmt_row([0.0, 0.0, 0.0]))
        lines.append(fmt_row([0.0, 0.0, 0.0]))
        # Dipole derivatives (3*N lines of 3D20.12)
        for _ in range(3 * natoms):
            lines.append(fmt_row([0.0, 0.0, 0.0]))
        # Lower-triangular force constants (3 per line)
        assert hess_ha_bohr2 is not None
        ndof = 3 * natoms
        lt_vals = [float(hess_ha_bohr2[i, j]) for i in range(ndof) for j in range(i + 1)]
        for k in range(0, len(lt_vals), 3):
            lines.append(fmt_row(lt_vals[k : k + 3]))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if len(sys.argv) < 4:
        print(
            "Usage: g09_external_mace.py <layer> <InputFile> <OutputFile> [MsgFile] [FChkFile] [MatElFile]",
            file=sys.stderr,
        )
        return 2

    in_path = Path(sys.argv[2])
    out_path = Path(sys.argv[3])
    msg_path = Path(sys.argv[4]) if len(sys.argv) >= 5 else None

    atoms, derivs, charge, spin = read_g09_external_input(in_path)
    model_spec = os.environ.get("MACE_EXT_MODEL", "auto")
    device = os.environ.get("MACE_EXT_DEVICE", "auto")
    dtype = os.environ.get("MACE_EXT_DTYPE", "float64")
    h_ang = float(os.environ.get("MACE_EXT_H_ANG", "0.002"))

    calc, model_label, used_device = load_mlip_calculator(
        model_spec=model_spec, device=device, dtype=dtype, symbols=atoms.get_chemical_symbols()
    )
    atoms.calc = calc

    energy_ev = float(atoms.get_potential_energy())
    forces_ev_a = atoms.get_forces()
    energy_ha = energy_ev / HARTREE_TO_EV
    # Gaussian External requires GRADIENT (+dE/dR = -Force) in Hartree/Bohr
    grad_ha_bohr = -forces_ev_a / HARTREE_PER_BOHR_TO_EV_PER_ANG

    hess = compute_numerical_hessian_ha_bohr2(atoms, calc, h_ang=h_ang) if derivs >= 2 else None
    write_g09_external_output(out_path, energy_ha, grad_ha_bohr, derivs, hess)

    if msg_path is not None:
        fmax = float(np.linalg.norm(forces_ev_a, axis=1).max())
        msg_path.write_text(
            f"[g09_external_mace] model={model_label} device={used_device} derivs={derivs} "
            f"E={energy_ha:.10f} Ha |F|max={fmax:.6f} eV/A (charge={charge} spin={spin})\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
