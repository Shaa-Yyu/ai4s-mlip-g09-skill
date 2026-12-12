#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mode C: Convert Gaussian 09W Force Logs -> MACE Fine-Tuning .extxyz Dataset

Extracts geometry, SCF energy (Hartree -> eV), and Cartesian forces (Hartree/Bohr -> eV/A)
from Normal-terminated Gaussian logs, filters extreme force outliers, and writes .extxyz
with REF_energy / REF_forces keys ready for `mace_run_train.exe`.

Example:
  python g09_logs_to_extxyz.py --inputs "dft_logs/*.log" --output dataset.extxyz --split-valid 0.1
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    HARTREE_PER_BOHR_TO_EV_PER_ANG,
    HARTREE_TO_EV,
    setup_ai4s_env,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import write  # noqa: E402


GEOM_PAT = re.compile(
    r"(?:Standard|Input) orientation:\s*\n\s*-+\s*\n.*?\n.*?\n\s*-+\s*\n(.*?)\n\s*-+",
    re.S,
)
SCF_PAT = re.compile(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*([-+]?\d+\.\d+(?:[Ee][+-]?\d+)?)")
FORCE_PAT = re.compile(
    r"Forces \(Hartrees/Bohr\)\s*\n[^\n]*\n\s*-+\s*\n(.*?)\n\s*-+",
    re.S,
)
CHGMULT_PAT = re.compile(r"Charge\s*=\s*([-+]?\d+)\s+Multiplicity\s*=\s*(\d+)")


def parse_geom_block(block: str) -> tuple[list[int], np.ndarray]:
    nums, pos = [], []
    for line in block.strip().splitlines():
        parts = line.split()
        if len(parts) >= 6:
            nums.append(int(parts[1]))
            pos.append([float(parts[3]), float(parts[4]), float(parts[5])])
    return nums, np.array(pos, dtype=float)


def parse_force_block(block: str) -> np.ndarray:
    forces = []
    for line in block.strip().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            forces.append([float(parts[2]), float(parts[3]), float(parts[4])])
    return np.array(forces, dtype=float) * HARTREE_PER_BOHR_TO_EV_PER_ANG


def parse_log_frames(log_path: Path, all_steps: bool = False) -> tuple[list[Atoms], str | None]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if "Normal termination of Gaussian" not in text or "Error termination" in text:
        return [], "not normal termination"

    geoms = GEOM_PAT.findall(text)
    scfs = SCF_PAT.findall(text)
    fblocks = FORCE_PAT.findall(text)

    if not geoms or not scfs or not fblocks:
        return [], "missing geometry, SCF energy, or Forces table (ensure 'Force' or 'Opt' in route)"

    cm = CHGMULT_PAT.search(text)
    charge = int(cm.group(1)) if cm else 0
    mult = int(cm.group(2)) if cm else 1

    frames: list[Atoms] = []
    if all_steps:
        n = min(len(geoms), len(scfs), len(fblocks))
        indices = list(range(n))
    else:
        indices = [-1]

    for idx in indices:
        nums, pos = parse_geom_block(geoms[idx])
        forces = parse_force_block(fblocks[idx])
        if len(nums) != len(forces) or len(nums) == 0:
            return [], f"atom count mismatch (geom={len(nums)}, forces={len(forces)})"
        energy_ev = float(scfs[idx][1]) * HARTREE_TO_EV
        atoms = Atoms(numbers=nums, positions=pos)
        atoms.info["REF_energy"] = energy_ev
        atoms.arrays["REF_forces"] = forces
        atoms.info["dft_method"] = scfs[idx][0]
        atoms.info["charge"] = charge
        atoms.info["spin"] = mult
        atoms.info["source_file"] = log_path.name
        frames.append(atoms)
    return frames, None


def resolve_input_files(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            files.extend(sorted(p.glob("*.log")))
            files.extend(sorted(p.glob("*.out")))
        elif any(ch in pat for ch in "*?[]"):
            files.extend(Path(m) for m in sorted(glob.glob(pat, recursive=True)))
        elif p.is_file():
            files.append(p)
    # Deduplicate preserving order
    seen = set()
    out = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            out.append(rf)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Mode C: Gaussian Force Logs -> MACE .extxyz")
    ap.add_argument("--inputs", nargs="+", required=True, help="Log files, directories, or glob patterns")
    ap.add_argument("--output", type=str, default="dataset.extxyz", help="Output .extxyz path")
    ap.add_argument("--all-steps", action="store_true", help="Export all Opt steps instead of final frame only")
    ap.add_argument("--max-force", type=float, default=20.0, help="Drop frames with |F|max > threshold (eV/A)")
    ap.add_argument("--split-valid", type=float, default=0.0, help="Optional validation fraction (e.g. 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = resolve_input_files(args.inputs)
    if not files:
        print("No input log files matched.", file=sys.stderr)
        return 1

    kept: list[Atoms] = []
    skipped: list[dict[str, str]] = []
    max_forces: list[float] = []
    energies: list[float] = []

    for f in files:
        frames, err = parse_log_frames(f, all_steps=args.all_steps)
        if err:
            skipped.append({"file": str(f), "reason": err})
            continue
        for fr in frames:
            fmax = float(np.linalg.norm(fr.arrays["REF_forces"], axis=1).max())
            if not np.isfinite(fr.info["REF_energy"]) or not np.isfinite(fmax):
                skipped.append({"file": str(f), "reason": "non-finite energy/forces"})
                continue
            if fmax > args.max_force:
                skipped.append({"file": str(f), "reason": f"|F|max={fmax:.2f} > {args.max_force}"})
                continue
            kept.append(fr)
            max_forces.append(fmax)
            energies.append(float(fr.info["REF_energy"]))

    if not kept:
        print(json.dumps({"kept_frames": 0, "skipped": skipped}, indent=2, ensure_ascii=False))
        return 1

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(out_path), kept, format="extxyz")

    train_path = valid_path = None
    if 0.0 < args.split_valid < 1.0 and len(kept) >= 2:
        rng = random.Random(args.seed)
        shuffled = list(kept)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * args.split_valid)))
        val_set = shuffled[:n_val]
        trn_set = shuffled[n_val:]
        train_path = out_path.with_name(out_path.stem + "_train.extxyz")
        valid_path = out_path.with_name(out_path.stem + "_valid.extxyz")
        write(str(train_path), trn_set, format="extxyz")
        write(str(valid_path), val_set, format="extxyz")

    summary = {
        "input_files": len(files),
        "kept_frames": len(kept),
        "skipped_count": len(skipped),
        "skipped": skipped,
        "energy_ev_min": round(min(energies), 6),
        "energy_ev_max": round(max(energies), 6),
        "fmax_ev_a_max": round(max(max_forces), 6),
        "output_extxyz": str(out_path),
        "train_extxyz": str(train_path) if train_path else None,
        "valid_extxyz": str(valid_path) if valid_path else None,
    }
    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
