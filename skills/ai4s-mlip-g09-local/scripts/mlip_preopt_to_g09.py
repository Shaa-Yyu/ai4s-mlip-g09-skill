#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mode A: MLIP GPU Pre-Optimization -> Validated 32-bit Gaussian 09W Job

Examples:
  # SMILES -> MACE-OFF23 pre-opt -> G09W Opt+Freq + formchk
  python mlip_preopt_to_g09.py --smiles "CCO" --name ethanol --model mace-off-medium \
      --route "#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq" --run-g09 --formchk

  # Existing XYZ/MOL/CIF -> MACE-MP-0 pre-opt -> write .gjf only
  python mlip_preopt_to_g09.py --input cluster.xyz --name li_cluster --model auto \
      --charge 1 --mult 1 --route "#p B3LYP/6-31G(d) em=gd3bj Opt"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    extract_last_geometry,
    load_mlip_calculator,
    run_g09,
    setup_ai4s_env,
    write_gjf,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import read, write  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402


def atoms_from_smiles(smiles: str, seed: int = 42) -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit 3D embedding failed for SMILES: {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    coords -= coords.mean(axis=0)
    return Atoms(symbols=symbols, positions=coords)


def main() -> int:
    ap = argparse.ArgumentParser(description="Mode A: MLIP GPU Pre-Opt -> Gaussian 09W")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", type=str, help="Input SMILES string (RDKit 3D + MMFF)")
    src.add_argument("--input", type=str, help="Input structure file (.xyz/.mol/.cif/.log/.gjf)")
    ap.add_argument("--name", type=str, default="job", help="Base job name")
    ap.add_argument("--outdir", type=str, default=".", help="Output directory")
    ap.add_argument("--model", type=str, default="auto", help="auto | mace-off-medium | mace-mp-small | chgnet | path.model")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    ap.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    ap.add_argument("--optimizer", type=str, default="LBFGS", choices=["LBFGS", "FIRE"])
    ap.add_argument("--fmax", type=float, default=0.02, help="MLIP convergence threshold (eV/A)")
    ap.add_argument("--steps", type=int, default=500, help="Max MLIP optimization steps")
    ap.add_argument("--skip-preopt", action="store_true", help="Skip MLIP relaxation (SP eval only)")
    ap.add_argument("--route", type=str, default="#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--mem", type=str, default="1GB")
    ap.add_argument("--run-g09", action="store_true", help="Execute local Gaussian 09W after prep")
    ap.add_argument("--auto-heal", action="store_true", help="Auto-retry Cartesian Opt once on FormBX")
    ap.add_argument("--formchk", action="store_true", help="Convert .chk to .fchk after G09 run")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    atoms = atoms_from_smiles(args.smiles) if args.smiles else read(args.input)
    calc, model_label, used_device = load_mlip_calculator(
        model_spec=args.model, device=args.device, dtype=args.dtype, symbols=atoms.get_chemical_symbols()
    )
    atoms.calc = calc

    t0 = time.perf_counter()
    e_init = float(atoms.get_potential_energy())
    f_init = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    nsteps = 0
    if not args.skip_preopt:
        opt_cls = LBFGS if args.optimizer == "LBFGS" else FIRE
        opt = opt_cls(atoms, logfile=str(outdir / f"{args.name}_mlip.log"))
        opt.run(fmax=args.fmax, steps=args.steps)
        nsteps = int(opt.nsteps)
    mlip_sec = time.perf_counter() - t0
    e_final = float(atoms.get_potential_energy())
    f_final = float(np.linalg.norm(atoms.get_forces(), axis=1).max())

    preopt_xyz = outdir / f"{args.name}_preopt.xyz"
    write(str(preopt_xyz), atoms)

    gjf_path = write_gjf(
        atoms=atoms,
        gjf_path=outdir / f"{args.name}.gjf",
        chk_name=f"{args.name}.chk",
        route=args.route,
        title=f"{args.name} ({model_label} pre-optimized, fmax={f_final:.4f} eV/A)",
        charge=args.charge,
        mult=args.mult,
        nproc=args.nproc,
        mem=args.mem,
    )

    report = {
        "name": args.name,
        "natoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "mlip": {
            "model": model_label,
            "device": used_device,
            "dtype": args.dtype,
            "steps": nsteps,
            "elapsed_s": round(mlip_sec, 3),
            "energy_init_ev": round(e_init, 6),
            "energy_final_ev": round(e_final, 6),
            "fmax_init_ev_a": round(f_init, 6),
            "fmax_final_ev_a": round(f_final, 6),
            "preopt_xyz": str(preopt_xyz),
        },
        "gjf_path": str(gjf_path),
        "g09": None,
    }

    if args.run_g09:
        g09_res = run_g09(gjf_path, run_formchk=args.formchk)
        if args.auto_heal and g09_res.get("has_formbx"):
            recovered = extract_last_geometry(g09_res["log_file"])
            if recovered is not None:
                cart_route = args.route.replace("Opt", "Opt=(Cartesian,MaxCycle=200)")
                if "Cartesian" not in cart_route:
                    cart_route += " Opt=(Cartesian,MaxCycle=200)"
                cart_gjf = write_gjf(
                    atoms=recovered,
                    gjf_path=outdir / f"{args.name}_cartesian.gjf",
                    chk_name=f"{args.name}_cartesian.chk",
                    route=cart_route,
                    title=f"{args.name} Cartesian FormBX recovery",
                    charge=args.charge,
                    mult=args.mult,
                    nproc=args.nproc,
                    mem=args.mem,
                )
                g09_res["auto_heal_retry"] = run_g09(cart_gjf, run_formchk=args.formchk)
        report["g09"] = g09_res

    summary_path = outdir / f"{args.name}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.run_g09 and not report["g09"].get("normal_termination"):
        retry = report["g09"].get("auto_heal_retry")
        if not (retry and retry.get("normal_termination")):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
