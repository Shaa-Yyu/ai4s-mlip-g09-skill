#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared portable environment, MLIP loader, and Gaussian 09W / 16 helpers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Physical constants (CODATA / ASE compatible)
BOHR_TO_ANG = 0.529177210903
HARTREE_TO_EV = 27.211386245988
HARTREE_PER_BOHR_TO_EV_PER_ANG = HARTREE_TO_EV / BOHR_TO_ANG

MACE_OFF_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

DFT_FUNC_TOKENS = (
    "b3lyp", "pbe", "m06", "wb97", "cam-b3lyp", "b97", "tpssh", "tpss",
    "b3pw91", "bhandhlyp", "hse", "mn15", "revpbe", "bp86", "blyp",
)


def setup_ai4s_env() -> str | None:
    """Redirect MLIP/PyTorch caches under AI4S_ROOT when set (before heavy imports)."""
    root = os.environ.get("AI4S_ROOT")
    if not root:
        return None
    cache = os.path.join(root, "cache")
    tmp = os.path.join(root, "tmp")
    os.makedirs(tmp, exist_ok=True)
    os.environ.setdefault("PIP_CACHE_DIR", os.path.join(cache, "pip"))
    os.environ.setdefault("UV_CACHE_DIR", os.path.join(cache, "uv"))
    os.environ.setdefault("TORCH_HOME", os.path.join(cache, "torch"))
    os.environ.setdefault("HF_HOME", os.path.join(cache, "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(cache, "xdg"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(cache, "matplotlib"))
    os.environ.setdefault("TEMP", tmp)
    os.environ.setdefault("TMP", tmp)
    return root


def choose_model_for_atoms(model_spec: str, symbols: list[str]) -> str:
    """Resolve 'auto' or fallback cleanly if MACE-OFF23 encounters unsupported elements."""
    elem_set = set(symbols)
    spec = model_spec.strip().lower()
    if spec == "auto":
        if elem_set.issubset(MACE_OFF_ELEMENTS):
            return "mace-off-medium"
        return "mace-mp-small"
    if spec.startswith("mace-off") and not elem_set.issubset(MACE_OFF_ELEMENTS):
        unsupported = sorted(elem_set - MACE_OFF_ELEMENTS)
        print(
            f"[Warn] Model '{model_spec}' does not support elements {unsupported}; "
            "falling back to 'mace-mp-small'."
        )
        return "mace-mp-small"
    return model_spec


def load_mlip_calculator(
    model_spec: str = "auto",
    device: str = "auto",
    dtype: str = "float64",
    symbols: list[str] | None = None,
):
    """Load MACE-OFF23, MACE-MP-0, CHGNet, or a custom local .model file."""
    setup_ai4s_env()
    import torch

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolved_spec = choose_model_for_atoms(model_spec, symbols or [])
    key = resolved_spec.strip().lower()

    if key in ("mace-off-small", "mace-off-medium", "mace-off-large"):
        from mace.calculators import mace_off
        size = key.split("-")[-1]
        calc = mace_off(model=size, device=resolved_device, default_dtype=dtype)
        return calc, f"MACE-OFF23-{size}", resolved_device

    if key in ("mace-mp-small", "mace-mp-medium", "mace-mp-large"):
        from mace.calculators import mace_mp
        size = key.split("-")[-1]
        calc = mace_mp(model=size, device=resolved_device, default_dtype=dtype)
        return calc, f"MACE-MP-0-{size}", resolved_device

    if key == "chgnet":
        from chgnet.model import CHGNet, CHGNetCalculator
        model = CHGNet.load(model_name="0.3.0", use_device=resolved_device, verbose=False)
        calc = CHGNetCalculator(model=model, use_device=resolved_device, on_isolated_atoms="ignore")
        return calc, "CHGNet-0.3.0", resolved_device

    model_path = Path(resolved_spec)
    if model_path.is_file():
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=str(model_path), device=resolved_device, default_dtype=dtype)
        return calc, f"MACE-custom({model_path.name})", resolved_device

    raise ValueError(
        f"Unsupported model spec '{model_spec}'. Choose from: auto, mace-off-small, "
        "mace-off-medium, mace-off-large, mace-mp-small, mace-mp-medium, chgnet, or a .model path."
    )


def parse_mem_mb(mem_str: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(GB|MB|MW)\s*", mem_str, re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized %mem format: '{mem_str}' (use e.g. 1GB, 800MB, 100MW)")
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "GB":
        return val * 1024.0
    if unit == "MB":
        return val
    return val * 8.0


def validate_g09_params(
    atomic_numbers: list[int],
    charge: int,
    mult: int,
    mem: str,
    route: str,
    auto_ultrafine: bool = True,
) -> str:
    """Validate Gaussian memory ceiling (32-bit G09W guard), electron parity, and Int=UltraFine."""
    enforce_32bit = os.environ.get("G09_32BIT", "1" if sys.platform == "win32" else "0") == "1"
    mem_mb = parse_mem_mb(mem)
    if enforce_32bit and mem_mb > 1500.0:
        raise ValueError(
            f"%mem={mem} (~{mem_mb:.0f} MB) exceeds 32-bit Gaussian 09W safe ceiling (1500 MB). "
            "Set --mem 1GB (or export G09_32BIT=0 for 64-bit Gaussian 09/16)."
        )
    if mult < 1:
        raise ValueError(f"Spin multiplicity must be >= 1, got {mult}")

    n_elec = int(sum(atomic_numbers)) - int(charge)
    if n_elec < 0:
        raise ValueError(f"Invalid electron count ({n_elec}) for charge={charge}")
    if (n_elec % 2) != ((mult - 1) % 2):
        raise ValueError(
            f"Charge/multiplicity parity mismatch: total electrons={n_elec} "
            f"(charge={charge}), multiplicity={mult}."
        )

    cleaned_route = route.strip()
    if not cleaned_route.startswith("#"):
        cleaned_route = "#p " + cleaned_route

    lower = cleaned_route.lower()
    is_dft = any(tok in lower for tok in DFT_FUNC_TOKENS)
    if auto_ultrafine and is_dft and "int=" not in lower and "integral" not in lower:
        cleaned_route += " Int=UltraFine"
    return cleaned_route


def write_gjf(
    atoms,
    gjf_path: str | Path,
    chk_name: str,
    route: str,
    title: str = "AI4S-MLIP -> Gaussian job",
    charge: int = 0,
    mult: int = 1,
    nproc: int = 4,
    mem: str = "1GB",
) -> Path:
    """Write a validated Gaussian .gjf file with >= 2 trailing blank lines."""
    if " " in chk_name:
        raise ValueError(f"%chk filename must not contain spaces: '{chk_name}'")
    validated_route = validate_g09_params(
        list(atoms.get_atomic_numbers()), charge=charge, mult=mult, mem=mem, route=route
    )

    lines = [
        f"%chk={chk_name}",
        f"%nprocshared={nproc}",
        f"%mem={mem}",
        validated_route,
        "",
        title,
        "",
        f"{charge} {mult}",
    ]
    for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        lines.append(f"{sym:<2s} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}")

    out_path = Path(gjf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n\n\n", encoding="utf-8")
    return out_path


def find_gaussian_binaries(g09_dir: str | None = None) -> tuple[Path, Path | None, str | None]:
    """Locate Gaussian executable (g16/g09) and formchk from GAUSS_EXEDIR or PATH."""
    g_root = g09_dir or os.environ.get("GAUSS_EXEDIR")
    candidates = ["g16.exe", "g09.exe"] if sys.platform == "win32" else ["g16", "g09"]
    fc_names = ["formchk.exe"] if sys.platform == "win32" else ["formchk"]

    if g_root:
        for name in candidates:
            p = Path(g_root) / name
            if p.is_file():
                fc = next((Path(g_root) / f for f in fc_names if (Path(g_root) / f).is_file()), None)
                return p, fc, str(g_root)

    for name in candidates:
        found = shutil.which(name)
        if found:
            p = Path(found)
            fc_found = next((shutil.which(f) for f in fc_names if shutil.which(f)), None)
            return p, (Path(fc_found) if fc_found else None), str(p.parent)

    raise FileNotFoundError(
        "Gaussian executable (g09/g16) not found. Set GAUSS_EXEDIR or add Gaussian to PATH."
    )


def run_g09(
    gjf_path: str | Path,
    log_path: str | Path | None = None,
    g09_dir: str | None = None,
    scratch_dir: str | None = None,
    run_formchk: bool = False,
) -> dict[str, Any]:
    """Execute local Gaussian (g09/g16) and optionally formchk."""
    g_exe, formchk_exe, resolved_root = find_gaussian_binaries(g09_dir)
    gjf = Path(gjf_path).resolve()
    log = Path(log_path).resolve() if log_path else gjf.with_suffix(".log")

    scr_root = scratch_dir or os.environ.get("GAUSS_SCRDIR") or str(gjf.parent / "_gscr")
    os.makedirs(scr_root, exist_ok=True)

    env = os.environ.copy()
    if resolved_root:
        env["GAUSS_EXEDIR"] = resolved_root
    env["GAUSS_SCRDIR"] = str(scr_root)

    proc = subprocess.run([str(g_exe), str(gjf), str(log)], cwd=str(gjf.parent), env=env)
    summary = parse_g09_summary(log)
    summary["exit_code"] = proc.returncode
    summary["fchk_path"] = None

    if run_formchk and formchk_exe and formchk_exe.is_file():
        chk_match = re.search(r"^\s*%chk\s*=\s*(\S+)", gjf.read_text(encoding="utf-8"), re.M | re.I)
        if chk_match:
            chk_path = Path(chk_match.group(1))
            if not chk_path.is_absolute():
                chk_path = gjf.parent / chk_path
            if chk_path.is_file():
                fchk_path = chk_path.with_suffix(".fchk")
                fc = subprocess.run(
                    [str(formchk_exe), str(chk_path), str(fchk_path)],
                    cwd=str(gjf.parent),
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if fc.returncode == 0 and fchk_path.is_file():
                    summary["fchk_path"] = str(fchk_path)
    return summary


def parse_g09_summary(log_path: str | Path) -> dict[str, Any]:
    """Extract termination status, SCF energy, Opt convergence, freqs, and FormBX flags."""
    p = Path(log_path)
    if not p.is_file():
        return {"log_file": str(p), "exists": False, "normal_termination": False}

    text = p.read_text(encoding="utf-8", errors="replace")
    normals = re.findall(r"Normal termination of Gaussian", text)
    err_link_m = re.search(r"Error termination via Lnk1e in .*?(l\d+)\.exe", text, re.I)
    has_error = bool(err_link_m or "Error termination" in text)
    has_formbx = bool(re.search(r"FormBX had a problem|Tors failed|Bend failed", text, re.I))

    scf_matches = re.findall(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*([-+]?\d+\.\d+(?:[Ee][+-]?\d+)?)", text)
    scf_method = scf_matches[-1][0] if scf_matches else None
    scf_hartree = float(scf_matches[-1][1]) if scf_matches else None

    conv_items = re.findall(
        r"(Maximum Force|RMS\s+Force|Maximum Displacement|RMS\s+Displacement)\s+[\d.\-]+\s+[\d.\-]+\s+(YES|NO)",
        text,
    )
    opt_converged = all(s == "YES" for _, s in conv_items[-4:]) if len(conv_items) >= 4 else None

    freqs: list[float] = []
    for m in re.finditer(r"Frequencies --\s+(.+)", text):
        for tok in m.group(1).split():
            try:
                freqs.append(float(tok))
            except ValueError:
                pass
    imag_freqs = [f for f in freqs if f < 0.0]

    return {
        "log_file": str(p),
        "exists": True,
        "normal_termination": len(normals) > 0 and not has_error,
        "normal_count": len(normals),
        "error_termination": has_error,
        "error_link": err_link_m.group(1).lower() if err_link_m else None,
        "has_formbx": has_formbx,
        "scf_method": scf_method,
        "scf_energy_hartree": scf_hartree,
        "scf_energy_ev": (scf_hartree * HARTREE_TO_EV) if scf_hartree is not None else None,
        "opt_converged": opt_converged,
        "imaginary_freq_count": len(imag_freqs),
        "lowest_freq_cm1": min(freqs) if freqs else None,
    }


def extract_last_geometry(log_path: str | Path):
    """Extract the last Standard/Input orientation from a Gaussian log as ASE Atoms."""
    from ase import Atoms

    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    pat = r"(?:Standard|Input) orientation:\s*\n\s*-+\s*\n.*?\n.*?\n\s*-+\s*\n(.*?)\n\s*-+"
    blocks = re.findall(pat, text, re.S)
    if not blocks:
        return None
    numbers, positions = [], []
    for line in blocks[-1].strip().splitlines():
        parts = line.split()
        if len(parts) >= 6:
            numbers.append(int(parts[1]))
            positions.append([float(parts[3]), float(parts[4]), float(parts[5])])
    return Atoms(numbers=numbers, positions=positions)
