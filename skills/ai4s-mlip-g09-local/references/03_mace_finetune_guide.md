# Fine-Tuning MACE from Gaussian `.extxyz` (8 GB GPU Safe)

## 1. Convert Gaussian Force Logs to `.extxyz`

```powershell
& $PY .\scripts\g09_logs_to_extxyz.py `
  --inputs "dft_logs\*.log" --output dataset.extxyz --split-valid 0.15 --max-force 20.0
```

Produces:
- `dataset_train.extxyz` (`info["REF_energy"]` in eV, `arrays["REF_forces"]` in eV/Å)
- `dataset_valid.extxyz`
- `dataset_summary.json`

## 2. Run MACE Fine-Tuning (`mace_run_train`)

```powershell
# Ensure cache variables point to your AI4S_ROOT before running
mace_run_train `
  --name="custom_mace_ft" `
  --foundation_model="<AI4S_ROOT>\cache\xdg\mace\MACE-OFF23_medium.model" `
  --train_file="dataset_train.extxyz" `
  --valid_file="dataset_valid.extxyz" `
  --energy_key="REF_energy" `
  --forces_key="REF_forces" `
  --E0s="average" `
  --multiheads_finetuning=False `
  --batch_size=4 `
  --valid_batch_size=4 `
  --max_num_epochs=80 `
  --lr=0.001 `
  --forces_weight=100.0 `
  --energy_weight=1.0 `
  --ema `
  --ema_decay=0.99 `
  --swa `
  --device=cuda `
  --default_dtype="float32" `
  --seed=42
```

> For inorganic/Li-ion systems, swap `--foundation_model` to your cached `MACE-MP-0` checkpoint (or pass `"small"` / `"medium"`).

## 3. Deploy & Evaluate the Fine-Tuned Model

Pass the trained model directly into any linkage script via `--model path/to/custom_mace_ft.model` (or `MACE_EXT_MODEL=path/to/custom_mace_ft.model` for Mode D):

```powershell
mace_eval_configs `
  --configs="dataset_valid.extxyz" `
  --model="custom_mace_ft.model" `
  --output="valid_pred.extxyz" `
  --device=cuda
```

Typical validation targets for a converged molecular MLIP:
- Energy RMSE: `< 1–3 meV/atom`
- Force RMSE: `< 20–50 meV/Å`
