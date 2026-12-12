<div align="center">

# AI4S-MLIP × Gaussian 联动 Skill

**将本地 GPU 机器学习势（`MACE-OFF23` / `MACE-MP-0` / `CHGNet`）与 `Gaussian 09W / 16` 打通为 4 种工程化工作流——既可作为 AI Agent Skill 即插即用，也可作为独立 Python 命令行工具直接运行。**

[English](./README.md) | 简体中文

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MACE](https://img.shields.io/badge/MLIP-MACE--OFF23%20%7C%20MACE--MP--0%20%7C%20CHGNet-00A86B.svg)](https://github.com/ACEsuit/mace)
[![Gaussian](https://img.shields.io/badge/QC-Gaussian%2009W%20%7C%2016-F59E0B.svg)](#)

</div>

---

## 为什么做这个项目？

日常计算化学与材料模拟中，机器学习势与量子化学天然互补：
- **机器学习势（`MACE`、`CHGNet`）**：在消费级 GPU 上毫秒级完成能量与受力计算，近似 $O(N)$ 复杂度，极擅长**多构象筛选、显式溶剂化团簇预弛豫、分子动力学（MD）**；但缺乏显式电子波函数，不能直接处理净电荷、自旋多重度、隐式溶剂（`SCRF`）、NMR 和 TD-DFT。
- **Gaussian（`G09W` / `G16`）**：提供高精度 DFT 电子结构、热力学与波谱；但复杂度高（$O(N^3\text{–}N^4)$），初始构型较差时极易步数暴涨、SCF 不收敛或触发 `FormBX` 报错，且 Windows 32 位 G09W 受限于 `%mem <= 1500MB`。

本项目把两者的 **4 种核心双向联动流程** 封装为标准 **AI Agent Skill**（兼容 Antigravity 等 `SKILL.md` 规范）与**开箱即用的 CLI 脚本集**。

```mermaid
flowchart LR
    A["SMILES / XYZ / CIF / MOL"] --> B["模式 A：GPU MLIP 预优化<br/>(MACE-OFF23 / MACE-MP-0 / CHGNet)"]
    A --> C["模式 B：RDKit ETKDGv3<br/>多构象批量初筛 + RMSD 去重"]
    B --> D["自动预检生成 .gjf<br/>(32位内存守卫 + FormBX 自愈)"]
    C --> D
    D --> E["Gaussian 09W / 16<br/>Opt+Freq / Force / NMR / TD-DFT"]
    E -->|"模式 C：Force 日志 -> eV / eV·Å⁻¹"| F["dataset.extxyz<br/>(REF_energy / REF_forces)"]
    F --> G["mace_run_train<br/>微调专属领域 MLIP"]
    E <-->|"模式 D：External 协议<br/>(Hartree / Bohr + 数值 Hessian)"| B
```

---

## 核心特性

- **完整覆盖 4 种联动模式**：
  1. **模式 A（`mlip_preopt_to_g09.py`）**：输入 SMILES 或 `.xyz`/`.mol`/`.cif` → GPU MLIP 弛豫 → 预检校验并生成 `.gjf` → 可选直接调用 Gaussian 求解、触发 `FormBX` 时自动切换 `Cartesian` 重试，以及 `formchk` 转换。
  2. **模式 B（`conformer_screen_to_g09.py`）**：RDKit ETKDGv3 生成多构象 → GPU 批量弛豫 → 能量 + Kabsch 重原子 RMSD 去重 → 导出 Top-K `.gjf`、CSV/JSON 排序表及批处理队列脚本。
  3. **模式 C（`g09_logs_to_extxyz.py`）**：批量解析正常终止的 Gaussian `Force` / `Opt` 日志 → 自动完成 Hartree/Bohr → eV/Å 单位换算与异常受力过滤 → 输出带 `REF_energy` / `REF_forces` 且支持 train/valid 划分的 `.extxyz`，直接喂给 `mace_run_train` 微调。
  4. **模式 D（`g09_external_mace.py` + `.cmd`/`.sh`）**：完整实现 Gaussian `External` 协议（含能量、`-force` 梯度符号转换及 `derivs == 2` 中心差分笛卡尔 Hessian），让 Gaussian 原生 Berny 优化器、`Opt=TS` 与 `IRC` 直接跑在本地 GPU MACE 上。
- **智能模型自动选型（`--model auto`）**：
  - 中性有机分子、溶剂与氢键/水团簇（`{H, C, N, O, F, P, S, Cl, Br, I}`）→ 自动选用 **`MACE-OFF23` (medium)**（ωB97M-D3(BJ)/def2-TZVPPD 级别）。
  - 含 Li、金属或周期性无机晶体体系 → 自动安全回退至 **`MACE-MP-0`** 或 **`CHGNet`**。
  - 全模式均支持直接加载你微调后的自定义 `.model` 权重。
- **内置工程安全护栏**：
  - 通过 `AI4S_ROOT` 自动隔离模型与临时缓存，避免污染系统盘/用户主目录。
  - 自动执行 Gaussian 输入预检：电荷与自旋电子数奇偶校验、G09 DFT 自动补全 `Int=UltraFine`、末尾空行检查、32 位 G09W `%mem <= 1500MB` 拦截（64 位 G09/G16 可设 `G09_32BIT=0` 放行）。

---

## 仓库目录结构

```text
ai4s-mlip-g09-skill/
├── README.md                                  # 英文说明文档
├── README_zh.md                               # 中文说明文档
├── GITHUB_ABOUT.md                            # GitHub 简介、Topics 与 Release 文案
├── LICENSE                                    # MIT 开源协议
└── skills/
    └── ai4s-mlip-g09-local/                   # 即插即用的 Agent Skill 目录
        ├── SKILL.md                           # Skill 主定义与触发规范
        ├── scripts/
        │   ├── _common.py                     # 公共环境注入、MLIP 加载与 Gaussian 封装
        │   ├── mlip_preopt_to_g09.py          # 模式 A：预优化 -> Gaussian
        │   ├── conformer_screen_to_g09.py     # 模式 B：多构象初筛 -> Top-K .gjf
        │   ├── g09_logs_to_extxyz.py          # 模式 C：Gaussian 日志 -> MACE .extxyz
        │   ├── g09_external_mace.py           # 模式 D：Gaussian External 协议适配器
        │   ├── g09_external_mace.cmd          # 模式 D：Windows External 包装脚本
        │   └── g09_external_mace.sh           # 模式 D：Linux/macOS External 包装脚本
        ├── resources/templates/
        │   ├── g09_force_label.gjf
        │   ├── g09_external_ts.gjf
        │   └── mace_finetune_args.json
        └── references/
            ├── 01_local_env_and_models.md
            ├── 02_linkage_workflows.md
            ├── 03_mace_finetune_guide.md
            └── 04_troubleshooting.md
```

---

## 安装与配置

### 1. 作为 AI Agent Skill 安装（兼容 Antigravity / `SKILL.md` 生态）

将 `skills/ai4s-mlip-g09-local/` 复制到全局或工作区 skills 目录即可自动生效：

- **全局安装（推荐，所有工作区通用）**：
  - Windows：`%USERPROFILE%\.gemini\config\skills\ai4s-mlip-g09-local\`
  - Linux/macOS：`~/.gemini/config/skills/ai4s-mlip-g09-local/`
- **工作区级安装**：
  - `<你的工作区>/.agents/skills/ai4s-mlip-g09-local/`

### 2. 配置 Python MLIP 环境

```bash
# 推荐 Python 3.11 + CUDA PyTorch + MLIP 依赖栈（使用 uv）
uv venv .venv --python 3.11
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv ase pymatgen rdkit mace-torch chgnet
```

### 3. 设置环境变量

```powershell
# Windows PowerShell 示例（按你本机实际目录填写）
$env:AI4S_ROOT    = "D:\Professional\AI4S-MLIP"       # 可选：用于重定向缓存和定位 .venv
$env:GAUSS_EXEDIR = "D:\Professional\Gaussian\G09W"   # g09.exe / g16 所在目录
$env:GAUSS_SCRDIR = "D:\Professional\Gaussian\Scratch"
# 若使用 64 位 Gaussian 09/16，请设置 $env:G09_32BIT = "0"
```

---

## 快速上手（4 种模式）

设 `$PY` 为 MLIP 虚拟环境中的 Python，`$SK` 为 `skills/ai4s-mlip-g09-local/scripts`：

### 模式 A：MLIP 预优化 → Gaussian DFT 精算
```powershell
& $PY "$SK\mlip_preopt_to_g09.py" `
  --smiles "C1COC(=O)O1" --name ec --outdir .\ec_job --model auto --fmax 0.02 `
  --route "#p B3LYP/6-31G(d) em=gd3bj Int=UltraFine Opt Freq" `
  --charge 0 --mult 1 --nproc 4 --mem 1GB --run-g09 --auto-heal --formchk
```

### 模式 B：多构象 GPU 初筛 → 导出 Top-K Gaussian 队列
```powershell
& $PY "$SK\conformer_screen_to_g09.py" `
  --smiles "CCCCO" --name butanol --outdir .\butanol_confs `
  --n-confs 30 --top-k 5 --model mace-off-medium `
  --route "#p B3LYP/6-311G(d,p) em=gd3bj Int=UltraFine Opt Freq"
```

### 模式 C：Gaussian Force 日志 → MACE 微调用 `.extxyz`
```powershell
& $PY "$SK\g09_logs_to_extxyz.py" `
  --inputs ".\dft_logs\*.log" --output .\dataset.extxyz --split-valid 0.15 --max-force 20.0
```
8 GB 显存安全的 `mace_run_train` 微调命令详见 [references/03_mace_finetune_guide.md](./skills/ai4s-mlip-g09-local/references/03_mace_finetune_guide.md)。

### 模式 D：Gaussian `External` 反调本地 GPU MACE
在 `.gjf` 路线卡中直接写：
```text
#p External="<脚本目录>\g09_external_mace.cmd" Opt=(NoMicro,MaxCycle=100)
```
- 可通过环境变量 `MACE_EXT_MODEL` 指定模型（`auto` | `mace-off-medium` | `mace-mp-small` | `chgnet` | `/path/to/custom.model`）。
- 过渡态初猜搜索可将优化关键字改为 `Opt=(TS,CalcFC,NoEigenTest,NoMicro)`（当 `derivs == 2` 时自动计算中心差分笛卡尔 Hessian）。

---

## 模型选型与物理边界

| 模型标识 | 元素覆盖 | 训练参考精度 | 推荐场景 |
|---|---|---|---|
| `mace-off-medium` | `H, C, N, O, F, P, S, Cl, Br, I` | ωB97M-D3(BJ)/def2-TZVPPD | 中性有机分子、电解液溶剂、氢键/水团簇 |
| `mace-mp-small` | 89 元素（H–Pu） | PBE / PBE+U (MPtrj) | Li⁺ 溶剂化壳、金属配合物、无机晶体 |
| `chgnet` | 89 元素（MPtrj） | PBE / PBE+U + 磁矩 | 锂电池正负极、无机固态电解质 |

> **物理边界提醒**：预训练 MLIP 不显式区分净电荷、自旋多重度与隐式溶剂（`SCRF`）。遇到带电离子（如 `Li+(EC)4`）、自由基或溶剂化自由能计算时，MLIP 仅用于**初始几何弛豫**，最终电子结构与能量务必交给 Gaussian DFT 计算。

---

## 开源协议与第三方致谢

- 本仓库中的脚本、模板与 Skill 文档采用 **[MIT License](./LICENSE)** 开源。
- 所调用的第三方软件与预训练模型权重遵循各自原有许可与引用要求：
  - **MACE / MACE-MP-0**（MIT）与 **MACE-OFF23**（ASL 学术许可，限非商业学术用途；Kovács et al., *arXiv:2312.15211*）
  - **CHGNet**（BSD-3；Deng et al., *Nature Machine Intelligence* 2023）
  - **ASE**、**RDKit**、**pymatgen**（开源）
  - **Gaussian 09W / 16**（商业软件，使用者需自行拥有合法授权）
