# Troubleshooting Guide (AI4S-MLIP + Gaussian)

## 1. `ModuleNotFoundError: No module named 'torch'/'mace'`
- **Cause**: Invoked system Python instead of the MLIP virtual environment.
- **Fix**: Run scripts explicitly with `<AI4S_ROOT>\.venv\Scripts\python.exe` (Windows) or `<AI4S_ROOT>/.venv/bin/python` (Linux/macOS).

## 2. Pretrained Weights Download to System Home Directory
- **Cause**: `XDG_CACHE_HOME` was not set before importing `mace`.
- **Fix**: Set `AI4S_ROOT` (all bundled scripts call `setup_ai4s_env()` before importing `torch`/`mace`) or export `XDG_CACHE_HOME` explicitly.

## 3. `MACE-OFF23` Fails on Li / Metal / Inorganic Atoms
- **Cause**: MACE-OFF23 only covers `{H, C, N, O, F, P, S, Cl, Br, I}`.
- **Fix**: Use `--model auto` (automatically falls back to `mace-mp-small`) or explicitly set `--model mace-mp-small` / `--model chgnet`.

## 4. 32-Bit Gaussian 09W Immediate Crash or `{Illegal System DLL Relocation}`
- **Cause A**: `%mem` exceeds ~1500 MB on 32-bit `g09.exe`.
  - **Fix**: Keep `--mem 1GB` (or `600MB`–`1000MB`). On 64-bit G09/G16, set `G09_32BIT=0` to disable the 1500 MB guard.
- **Cause B**: Running 32-bit `g09.exe` inside a Windows AppContainer sandbox.
  - **Fix**: Run in a normal terminal or with `BypassSandbox: true`.
- **Cause C**: Multi-core SMP failure on large jobs in 32-bit G09W.
  - **Fix**: Reduce `--nproc 4` to `--nproc 1`.

## 5. Gaussian `FormBX had a problem` / `Tors failed` / `Bend failed` (L103)
- **Cause**: Redundant internal coordinate breakdown on explicit solvent shells or near-linear angles.
- **Fix**: Pass `--auto-heal` to `mlip_preopt_to_g09.py` to automatically extract the last `Standard orientation` and retry with `Opt=(Cartesian,MaxCycle=200)`.

## 6. Gaussian `External` Fails or Diverges Uphill
- **Cause A**: Unquoted script path or spaces in path.
  - **Fix**: Wrap the wrapper path in double quotes in the route card: `#p External="<path>\g09_external_mace.cmd" Opt=(NoMicro,MaxCycle=100)`.
- **Cause B**: Wrong gradient sign (External expects **gradient** = `-forces`, not forces).
  - **Fix**: Use the bundled `g09_external_mace.py` which applies `-forces` and Hartree/Bohr unit conversion.

## 7. CUDA Out-of-Memory on 8 GB GPUs
- **Fix**: Use `--dtype float32` for large clusters (> 150 atoms) and keep fine-tuning `--batch_size=2` or `4`.
