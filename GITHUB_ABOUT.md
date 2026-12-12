# GitHub 仓库简介与发布文案（可直接复制）

## 1. 推荐仓库名（Repository Name）
- 首选：`ai4s-mlip-g09-skill`
- 备选：`mlip-gaussian-bridge` / `mace-gaussian-skill`

## 2. GitHub About / Description（单行简介，限制 350 字符内）

- **English (Recommended for GitHub About)**:
  > Agent Skill & CLI bridge linking local GPU MLIPs (MACE-OFF23, MACE-MP-0, CHGNet) with Gaussian 09W/16: pre-opt, conformer screening, Force→extxyz fine-tuning, and External=MACE.

- **中文版（用于简介 / 知乎 / 公众号介绍）**:
  > 将本地 GPU 机器学习势（MACE-OFF23 / MACE-MP-0 / CHGNet）与 Gaussian 09W/16 打通的 AI Agent Skill 与命令行工具集：支持预优化精算、多构象初筛、DFT Force 日志转 .extxyz 微调与 External 反调 GPU MACE。

## 3. GitHub Topics（标签，直接粘贴到 About → Topics）
`mlip` `mace` `chgnet` `gaussian` `computational-chemistry` `quantum-chemistry` `ai4s` `ase` `rdkit` `agent-skill` `antigravity`

## 4. Release v1.0.0 发布说明（双语）

### English
**`ai4s-mlip-g09-skill v1.0.0` — Initial Public Release**

- Added drop-in Agent Skill (`skills/ai4s-mlip-g09-local/`) and standalone CLI scripts covering 4 MLIP ↔ Gaussian workflows:
  - **Mode A**: GPU MLIP pre-optimization → validated Gaussian `.gjf` + optional execution, `FormBX` Cartesian auto-heal, and `formchk`.
  - **Mode B**: RDKit ETKDGv3 multi-conformer screening on GPU with Kabsch heavy-atom RMSD deduplication → Top-K `.gjf` batch queue.
  - **Mode C**: Gaussian `Force`/`Opt` log converter to MACE `.extxyz` (`REF_energy` / `REF_forces`, automatic Hartree/Bohr → eV/Å conversion, outlier filtering, train/valid split).
  - **Mode D**: Gaussian `External` protocol adapter (`g09_external_mace.py` + Windows `.cmd` & Linux/macOS `.sh` wrappers) with energy, `-force` gradient, and numerical Hessian (`derivs == 2`).
- Built-in `--model auto` selector (`MACE-OFF23` for organic/water clusters, automatic fallback to `MACE-MP-0` / `CHGNet` for Li/metals/inorganics).
- Portable environment-variable configuration (`AI4S_ROOT`, `GAUSS_EXEDIR`, `GAUSS_SCRDIR`, `G09_32BIT`).

### 中文
**`ai4s-mlip-g09-skill v1.0.0` — 首个公开发布版本**

- 提供即插即用的 AI Agent Skill（`skills/ai4s-mlip-g09-local/`）与 4 模式独立脚本：
  - **模式 A**：GPU MLIP 预优化 → 自动预检 `.gjf` → 可选直接跑 Gaussian、`FormBX` 自动回退 Cartesian 与 `formchk`。
  - **模式 B**：RDKit 多构象生成 → GPU 批量弛豫与 Kabsch 重原子 RMSD 去重 → Top-K `.gjf` 与串行队列。
  - **模式 C**：Gaussian `Force`/`Opt` 日志转 MACE 微调用 `.extxyz`（自动完成 Hartree/Bohr → eV/Å 换算、异常受力过滤与 train/valid 划分）。
  - **模式 D**：Gaussian `External` 协议适配器（含 Windows `.cmd` 与 Linux/macOS `.sh` 包装器），支持能量、梯度与 `derivs == 2` 数值 Hessian。
- 内置 `--model auto` 智能选型（有机分子自动用 `MACE-OFF23`，含 Li/金属自动回退 `MACE-MP-0`）。
- 全面去路径硬编码，支持 `AI4S_ROOT` / `GAUSS_EXEDIR` / `GAUSS_SCRDIR` / `G09_32BIT` 环境变量控制。

## 5. 一键推送到 GitHub 命令参考

```powershell
cd path/to/ai4s-mlip-g09-skill
git init -b main
git add .
git commit -m "feat: initial release of ai4s-mlip-g09-skill v1.0.0"
# 在 GitHub 网页新建空仓库 ai4s-mlip-g09-skill 后执行：
git remote add origin https://github.com/Shaa-Yyu/ai4s-mlip-g09-skill.git
git push -u origin main
```
> 打包好的发布压缩包位于 `dist/ai4s-mlip-g09-skill-v1.0.0.zip`，可直接上传到 GitHub Releases 的 `v1.0.0` 附件中。
