#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mode B: RDKit Multi-Conformer Generation -> GPU MLIP Screening -> Top-K Gaussian 09W Queue

Example:
  python conformer_screen_to_g09.py --smiles "CCCCO" --name butanol --n-confs 20 --top-k 5 \
      --model mace-off-medium --route "#p B3LYP/6-311G(d,p) em=gd3bj Int=UltraFine Opt Freq"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_mlip_calculator, setup_ai4s_env, write_gjf  # noqa: E402

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import write  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402

EV_TO_KCAL = 23.060547830619


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Aligned RMSD between two (N, 3) coordinate arrays using Kabsch SVD."""
    p_c = P - P.mean(axis=0)
    q_c = Q - Q.mean(axis=0)
    H = p_c.T @ q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    diff = (p_c @ R.T) - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def generate_rdkit_conformers(smiles: str, n_confs: int, seed: int = 42) -> list[Atoms]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.25
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not cids:
        raise RuntimeError(f"RDKit failed to embed conformers for {smiles}")
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=300)

    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    confs: list[Atoms] = []
    for cid in cids:
        conf = mol.GetConformer(cid)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
        coords -= coords.mean(axis=0)
        confs.append(Atoms(symbols=symbols, positions=coords))
    return confs


def main() -> int:
    ap = argparse.ArgumentParser(description="Mode B: Multi-Conformer MLIP Screening -> Top-K G09W")
    ap.add_argument("--smiles", type=str, required=True, help="Input molecule SMILES")
    ap.add_argument("--name", type=str, default="mol", help="Base project name")
    ap.add_argument("--outdir", type=str, default=".", help="Output directory")
    ap.add_argument("--n-confs", type=int, default=20, help="Number of RDKit ETKDGv3 conformers")
    ap.add_argument("--top-k", type=int, default=5, help="Max unique lowest-energy conformers to export")
    ap.add_argument("--window-ev", type=float, default=0.25, help="Energy window above global minimum (eV)")
    ap.add_argument("--energy-tol", type=float, default=0.005, help="Energy dedup threshold (eV)")
    ap.add_argument("--rmsd-tol", type=float, default=0.25, help="Heavy-atom RMSD dedup threshold (A)")
    ap.add_argument("--model", type=str, default="auto")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    ap.add_argument("--optimizer", type=str, default="LBFGS", choices=["LBFGS", "FIRE"])
    ap.add_argument("--fmax", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--route", type=str, default="#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--mem", type=str, default="1GB")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    raw_confs = generate_rdkit_conformers(args.smiles, n_confs=args.n_confs, seed=args.seed)
    calc, model_label, used_device = load_mlip_calculator(
        model_spec=args.model, device=args.device, dtype=args.dtype, symbols=raw_confs[0].get_chemical_symbols()
    )

    opt_cls = LBFGS if args.optimizer == "LBFGS" else FIRE
    relaxed: list[tuple[float, float, int, int, Atoms]] = []
    for idx, atoms in enumerate(raw_confs):
        work = atoms.copy()
        work.calc = calc
        opt = opt_cls(work, logfile=None)
        opt.run(fmax=args.fmax, steps=args.steps)
        e = float(work.get_potential_energy())
        fmax = float(np.linalg.norm(work.get_forces(), axis=1).max())
        work.info["mlip_energy_ev"] = e
        work.info["mlip_fmax_ev_a"] = fmax
        work.info["raw_conf_id"] = idx
        relaxed.append((e, fmax, int(opt.nsteps), idx, work))

    relaxed.sort(key=lambda x: x[0])
    e_min = relaxed[0][0]
    heavy_mask = np.array([z > 1 for z in relaxed[0][4].get_atomic_numbers()])
    if not heavy_mask.any():
        heavy_mask = np.ones(len(relaxed[0][4]), dtype=bool)

    unique: list[tuple[float, float, int, int, Atoms]] = []
    for item in relaxed:
        e, fmax, nsteps, raw_idx, atoms = item
        if (e - e_min) > args.window_ev and len(unique) >= 1:
            continue
        is_dup = False
        pos_h = atoms.get_positions()[heavy_mask]
        for ue, _, _, _, uatoms in unique:
            if abs(e - ue) <= args.energy_tol:
                rmsd = kabsch_rmsd(pos_h, uatoms.get_positions()[heavy_mask])
                if rmsd <= args.rmsd_tol:
                    is_dup = True
                    break
        if not is_dup:
            unique.append(item)
        if len(unique) >= args.top_k:
            break

    # Save all relaxed structures and Top-K .gjf files
    write(str(outdir / f"{args.name}_conformers_unique.extxyz"), [u[4] for u in unique])

    rows = []
    ps_lines = [
        "$ErrorActionPreference = 'Stop'",
        "$G09Dir = $env:GAUSS_EXEDIR; if (-not $G09Dir) { throw 'Set $env:GAUSS_EXEDIR to your Gaussian installation directory.' }",
        "$ScrDir = if ($env:GAUSS_SCRDIR) { $env:GAUSS_SCRDIR } else { Join-Path $PSScriptRoot '_gscr' }",
        "New-Item -ItemType Directory -Path $ScrDir -Force | Out-Null",
        "$env:GAUSS_EXEDIR = $G09Dir; $env:GAUSS_SCRDIR = $ScrDir",
    ]
    for rank, (e, fmax, nsteps, raw_idx, atoms) in enumerate(unique, start=1):
        de_ev = e - e_min
        de_kcal = de_ev * EV_TO_KCAL
        tag = f"{args.name}_conf_{rank:02d}"
        gjf_path = write_gjf(
            atoms=atoms,
            gjf_path=outdir / f"{tag}.gjf",
            chk_name=f"{tag}.chk",
            route=args.route,
            title=f"{tag} ({model_label}, dE={de_kcal:.2f} kcal/mol)",
            charge=args.charge,
            mult=args.mult,
            nproc=args.nproc,
            mem=args.mem,
        )
        rows.append({
            "rank": rank,
            "name": tag,
            "raw_conf_id": raw_idx,
            "energy_ev": round(e, 6),
            "rel_energy_ev": round(de_ev, 6),
            "rel_energy_kcal": round(de_kcal, 4),
            "fmax_ev_a": round(fmax, 6),
            "opt_steps": nsteps,
            "gjf_path": str(gjf_path),
        })
        ps_lines.append(f"Write-Host 'Running {tag}.gjf ...'; & (Join-Path $G09Dir 'g09.exe') '{tag}.gjf' '{tag}.log'")

    csv_path = outdir / f"{args.name}_conformer_ranking.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    queue_ps1 = outdir / f"run_{args.name}_g09_queue.ps1"
    queue_ps1.write_text("\n".join(ps_lines) + "\n", encoding="utf-8-sig")

    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'G_BIN="$(command -v g16 || command -v g09 || true)"',
        'if [[ -z "$G_BIN" && -n "${GAUSS_EXEDIR:-}" ]]; then G_BIN="${GAUSS_EXEDIR}/g16"; [[ -x "$G_BIN" ]] || G_BIN="${GAUSS_EXEDIR}/g09"; fi',
        'if [[ -z "$G_BIN" || ! -x "$G_BIN" ]]; then echo "Gaussian (g16/g09) not found." >&2; exit 1; fi',
    ] + [f'echo "Running {r["name"]}.gjf ..."; "$G_BIN" "{r["name"]}.gjf" "{r["name"]}.log"' for r in rows]
    queue_sh = outdir / f"run_{args.name}_g09_queue.sh"
    queue_sh.write_bytes(("\n".join(sh_lines) + "\n").encode("utf-8"))

    summary = {
        "name": args.name,
        "smiles": args.smiles,
        "model": model_label,
        "device": used_device,
        "generated_confs": len(raw_confs),
        "selected_unique_top_k": len(unique),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ranking_csv": str(csv_path),
        "queue_script": str(queue_ps1),
        "top_conformers": rows,
    }
    (outdir / f"{args.name}_conformer_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
