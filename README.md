# PedoDepth-Global

**An Open Global Benchmark, Multi-Architecture Deep/Tree Modeling Suite, Physical Attribution Framework, and Collaborative Soil-Profile Repository for A-Horizon ($A$) and Solum ($S$) Thickness**

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data License: CC-BY-4.0](https://img.shields.io/badge/Data_License-CC--BY--4.0-brightgreen.svg)](LICENSE)
[![Profiles: 72,921](https://img.shields.io/badge/Soil_Profiles-72%2C921-orange.svg)](DATA_DICTIONARY.md)
[![Spatial Buffer: >=25 km](https://img.shields.io/badge/Spatial_Clearance-%E2%89%A525.00_km-purple.svg)](DATA_DICTIONARY.md)
[![Validate Contributions](https://github.com/Quan05-TP/PedoDepth-Global/actions/workflows/validate_contribution.yml/badge.svg)](.github/workflows/validate_contribution.yml)

> **中文简介 | Overview:** **PedoDepth-Global** 是一个面向全球土壤 **A 层（表土腐殖质层，$A_{\text{cm}}$）** 与 **S 层（发生层/土体厚度，$S_{\text{solum}}$）** 厚度预测与机理解析的开放科研基准仓库。仓库完整开源了经过严格 **≥25 km 空间防泄漏缓冲审计** 的 **72,921 条全球实测土壤剖面数据集**（含 100% 覆盖的原生 90 m Copernicus `GLO-90` 地形特征与剖面右删失审计伴随表）、多架构融合算法（`TabM + CatBoost + XGBoost + Pre-Registered OOF Residual Kriging`）、四因子（温度 `T` / 降水 `P` / 土地利用 `L` / 侵蚀 `E`）Shapley/ALE/符号回归与 Heimsath–Norton 物理模型对标代码、4 轮独立审计报告，以及**面向合作者的自动化数据上传与 CI 质检流水线**。欢迎全球合作者通过 Pull Request 在 `data/contributions/` 上传新实测剖面数据！

---

## System Architecture & Workflow

```mermaid
flowchart LR
    A["Global Soil Profiles<br/>72,921 rows (WoSIS + KSSL)<br/>Strict >=25 km Buffer"] --> B["Multi-Scale Earth System Stack<br/>966 Covariates + 100% Native 90m GLO-90<br/>+ 0.1° 2D Patches + Exact 8-Class WorldCover"]
    B --> C["Horizon Censoring Audit Sidecar<br/>51.5% Test S Right-Censored<br/>(Loss & Eval ONLY — Never Input)"]
    B --> D["Multi-Architecture Learners<br/>Dual-Scale TabM + CatBoost + XGBoost<br/>+ Pre-Registered OOF RK (S >= A Enforced)"]
    C --> D
    D --> E["Dual-Scale Evaluation<br/>Single-Point R² + 0.1° Raw/TRUE R²<br/>2,500x Single-Block Paired Bootstrap"]
    D --> F["Mechanistic Attribution<br/>16-Subset Shapley + LOFO + ALE<br/>Symbolic Regression vs Heimsath & Norton"]
    G["Collaborator PR Upload<br/>data/contributions/"] --> H["GitHub Actions CI<br/>Schema + S>=A + >=25 km Audit"] --> A
```

---

## Key Highlights & Verified Benchmark Results

All evaluations use the **frozen global test set (`n = 9,377` profiles across `481` merged single-cell spatial blocks)** with strict **`>= 25.06 km` inter-fold spatial CV** and **`0.0%` physical ordering violations (`S_solum >= A`)**.

### 1. Global Predictive Performance (`A_cm` & `S_solum_cm`)

| Target | Model | Track / Leakage Hygiene | Val pt $R^2$ | Test pt $R^2$ | Test RMSE (cm) | Test $0.1^\circ$ Raw $R^2$ | Test $0.1^\circ$ TRUE $R^2$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | `P1_PureExogenous_Full100` | Pure Exogenous (no soil maps/coords) | 0.2113 | 0.2503 | 10.94 | 0.3131 | 0.4499 |
| **A** | `H0_PtHuber_Fold80` | Pure Clean Baseline (TabM Pt-Huber) | 0.2431 | 0.2911 | 10.64 | 0.3595 | 0.5166 |
| **A** | `H1_DSHuber_25_10_Fold80` | Pure Clean (Dual-Scale Huber) | 0.2435 | 0.2937 | 10.62 | 0.3641 | 0.5232 |
| **A** | `D1_H1_GLO90_Full100` | Pure Clean (+100% Native 90 m GLO-90) | 0.2454 | 0.2986 | 10.58 | 0.3696 | 0.5311 |
| **A** | **`Final_Clean_MultiArch_PreRegRK`** | **Pure Clean SOTA (Zero Stage-9 OOF)** | **0.2522** | **0.3078** | **10.51** | **0.3810** | **0.5475** |
| **A** | **`Final_BridgeS9_MultiArch_PreRegRK`** | **Full Deployable SOTA** | **0.2566** | **0.3094** | **10.50** | **0.3830** | **0.5504** |
| **S** | `P1_PureExogenous_Full100` | Pure Exogenous (no soil maps/coords) | 0.2213 | 0.2830 | 49.85 | 0.3548 | 0.4934 |
| **S** | `H0_PtHuber_Fold80` | Pure Clean Baseline (TabM Pt-Huber) | 0.3130 | 0.3735 | 46.60 | 0.4467 | 0.6212 |
| **S** | `Final_Clean_MultiArch_NoRK` | Pure Clean Multi-Arch (No RK) | 0.3252 | 0.3802 | 46.35 | 0.4549 | 0.6325 |
| **S** | **`Final_Clean_MultiArch_Full100Hybrid_RK`** | **Pure Clean SOTA (Zero Stage-9 OOF)** | **0.3233** | **0.3818** | **46.29** | **0.4567** | **0.6351** |
| **S** | **`Final_BridgeS9_MultiArch_Full100Hybrid_RK`** | **Full Deployable SOTA** | **0.3262** | **0.3812** | **46.31** | **0.4572** | **0.6357** |

- **Paired 2,500× Single-Block Bootstrap Gains (Pure Clean SOTA vs `H0_Full100`):**
  - **A-layer:** $\Delta\text{pt }R^2 = +0.0134\ [+0.0043, +0.0229]$ ($P = 0.999$), $\Delta 0.1^\circ\text{TRUE }R^2 = +0.0244\ [+0.0084, +0.0407]$ ($P = 0.999$).
  - **S-layer:** $\Delta\text{pt }R^2 = +0.0093\ [+0.0004, +0.0179]$ ($P = 0.981$).
- **Continental Performance (`Final_BridgeS9_MultiArch_PreRegRK`):**
  - **Northern America (`n = 6,112`):** A-layer `ptR² = 0.3193` / `$0.1^\circ$ TRUE = 0.6437`; S-layer `ptR² = 0.4239` / **`$0.1^\circ$ TRUE = 0.8022`**.
  - **Africa (`n = 2,206`):** A-layer `ptR² = 0.2872` / `$0.1^\circ$ TRUE = 0.4928`; S-layer `ptR² = 0.1220` (`74.5%` right-censored pits!).

### 2. Four-Factor Mechanistic Attribution (`T, P, L, E`)

Evaluated via exact **16-subset Shapley decomposition & Leave-One-Factor-Out (LOFO)** over strict `C_geo` (`27` pure geographic/geological controls, 2,500× block bootstrap):

| Target | `C_geo` Base pt $R^2$ | Full `+T,P,L,E` pt $R^2$ | Total Gain | Shapley Ranking (pt $R^2$, $P > 0$) | Unique LOFO #1 |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **A-layer ($A$)** | `0.1406` | `0.2509` | **`+0.1104`** | **`L (+0.0494, 100%)`** > `P (+0.0301, 100%)` > `T (+0.0258, 100%)` >> `E (+0.0051, n.s.)` | **`L (+0.0319, 100%)`** |
| **S-layer ($S$)** | `0.2245` | `0.2787` | **`+0.0542`** | **`T (+0.0206, 100%)`** > `P (+0.0141, 100%)` > `E (+0.0129, 96.6%)` > `L (+0.0066, 94.8%)` | **`E (+0.0109, 90.4%)`** |

- **Built-Up Impervious Sealing Test (`WorldCover Built_50`):** Replacing `+20%` of cropland/grassland/forest with built-up cover yields only **`+0.06 to +0.08 cm`** shift in $A$ and **`+0.29 to +0.69 cm`** in $S$ inside the full clean model (`results/attribution/built_sealing_sensitivity.json`), reflecting both weak marginal sensitivity in rural soil-survey data and severe under-sampling of excavated urban Technosols in legacy archives.

### 3. Symbolic Regression vs. Physical Weathering Models (Heimsath 1997 & Norton 2014)

Head-to-head comparison on disjoint confirmation (`n = 9,703`) and frozen global test (`n = 9,377`), plus the strict modern confirmed-CR hillslope domain (`HN_Domain_S_ModernCR`):

| Model Family | Global $A$ Test pt $R^2$ ($0.1^\circ$ TRUE) | Global $S$ Test pt $R^2$ ($0.1^\circ$ TRUE) | Confirmed-CR Hillslope $S$ Test pt $R^2$ ($0.1^\circ$ TRUE) |
| :--- | :---: | :---: | :---: |
| `M1a` Heimsath (1997) Diffusive Curvature (`GLO-90`) | `0.0100` (`0.0155`) | `-0.0178` (`-0.0331`) | `-0.0168` (`-0.0383`) |
| `M2a` Norton (2014) Arrhenius Weathering ($E_a = 59.4$ kJ/mol) | `0.0359` (`0.0630`) | `0.0046` (`0.0084`) | `0.0099` (`0.0186`) |
| `M2b` Norton (2014) Free-$E_a$ Climate Weathering | `0.0304` (`0.0527`) | `0.0208` (`0.0391`) | `0.0295` (`0.0611`) |
| `M3` Norton (2014) + WorldCover Land-Use Extension | `0.0753` (`0.1385`) | `0.0382` (`0.0712`) | **`0.0812` (`0.1716`)** |
| **Symbolic Regression (`SR_All4_Best`)** | **`0.0894` (`0.1691`)** | **`0.0910` (`0.1686`)** | `0.0729` (`0.1598`) |
| Benchmark Flexible Upper Bound (`GAM_All4`) | `0.0682` (`0.1288`) | `0.0971` (`0.1775`) | `0.0681` (`0.1488`) |

> **Scientific Honesty Note (from our 4-Round Independent Audit):**
> 1. **Right-Censoring:** `51.5%` of frozen test $S$ profiles stop inside the solum before reaching `C`/`R`. Models trained on raw $S$ therefore predict *surveyed observable solum thickness*, not uncensored regolith depth to bedrock.
> 2. **Multi-Round Benchmark Exposure:** Because architectural ablations were evaluated across two iterative rounds against the frozen test set, all headline gains are reported with strict `val`-selected weights, nested OOF components, and 2,500× single-block paired bootstrap CIs. Full audit critiques are archived transparently in [`docs/audits/`](docs/audits/).

---

## Repository Structure

```text
PedoDepth-Global/
├── README.md                                  # Project overview, benchmark tables & quickstart
├── CONTRIBUTING.md                            # Collaborator data & model submission protocol
├── DATA_DICTIONARY.md                         # Complete schema, censoring flags & feature tracks
├── CITATION.cff                               # Standard machine-readable citation metadata
├── LICENSE                                    # MIT (code) + CC-BY-4.0 (released data tables)
├── requirements.txt                           # Python dependencies
├── .github/
│   ├── PULL_REQUEST_TEMPLATE/data_contribution.md
│   └── workflows/validate_contribution.yml    # Automated CI validator on collaborator PRs
├── data/
│   ├── load_dataset.py                        # One-line loader reassembling all zstd Parquet shards
│   ├── benchmark/                             # Frozen train/val/test, censoring sidecar, 90m GLO-90, tracks
│   ├── supplement/                            # Certified >=25.05 km extra WoSIS (26k) & KSSL (5k)
│   ├── nested_caches/                         # Strictly nested OOF teacher, 2D CNN & SR caches
│   └── contributions/                         # Collaborator upload dropzone + CSV/YAML templates
├── src/
│   ├── data_pipeline/                         # Data QA, censoring sidecar, 90m GLO-90 extraction, sharding
│   ├── models/                                # Dual-scale TabM, Patch CNN, CatBoost/XGBoost & OOF RK fusion
│   ├── attribution/                           # 16-subset Shapley, ALE, SR vs Heimsath-Norton & sealing audit
│   └── validation/validate_contribution.py    # Automated schema, S>=A & >=25 km spherical buffer validator
├── results/
│   ├── leaderboards/                          # Full Round-1, Round-2 ablation & Final multi-arch CSVs
│   ├── attribution/                           # Certified Shapley, ALE, WC swaps, SR vs Physics & sealing JSON/CSVs
│   ├── diagnostics/                           # QA reports, GLO-90 coverage & 2,500x bootstrap diagnostics
│   └── predictions/                           # Out-of-sample test prediction tables for independent verification
└── docs/
    └── audits/                                # 4 rounds of independent methodological & statistical audits
```

---

## Quickstart

### 1. Clone & Install

All data shards are `< 45 MB` (`zstd`-compressed Parquet) — **no Git LFS required**:

```bash
git clone https://github.com/Quan05-TP/PedoDepth-Global.git
cd PedoDepth-Global
pip install -r requirements.txt
```

### 2. Load the Unified 72,921-Profile Dataset

```python
from data.load_dataset import load_pedodepth

df, sidecar, tracks = load_pedodepth(include_extra=True, merge_glo90=True)
print(df.shape)                      # (72921, 966)
print(df["split"].value_counts())    # train: 26675, val: 5578, test: 9377, extra: 31291

# Certified leak-free Pure Clean covariates (859 features; zero Stage-9 OOF, zero quarantined rasters)
clean_cols = tracks["S11R2_Full_Clean"]
```

### 3. Validate a Collaborator Data Contribution Locally

```bash
python src/validation/validate_contribution.py \
    data/contributions/TEMPLATE_profiles.csv \
    --metadata data/contributions/TEMPLATE_metadata.yaml
```

---

## Collaborator Data Uploads (欢迎合作者上传新实测数据!)

We actively invite soil scientists, field ecologists, and regional survey teams to contribute new field-measured $A$-horizon and solum ($S$) profile datasets—especially from **under-sampled regions (Asia, South America, Africa, Europe, Oceania, permafrost, high-relief mountains, and urban Technosols)**.

1. Copy [`data/contributions/TEMPLATE_profiles.csv`](data/contributions/TEMPLATE_profiles.csv) and [`TEMPLATE_metadata.yaml`](data/contributions/TEMPLATE_metadata.yaml) into a new folder:
   `data/contributions/<YYYY>_<institution>_<region>/`
2. Run `python src/validation/validate_contribution.py` locally to confirm schema, `S >= A` consistency, censoring tags, and exact spherical clearance against frozen `bench_val`/`bench_test`.
3. Open a Pull Request — **GitHub Actions CI automatically validates your dataset** and posts a structured clearance report.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`data/contributions/README.md`](data/contributions/README.md) for the full step-by-step protocol.

---

## Citation

If you use **PedoDepth-Global** data, models, or attribution benchmarks in your research, please cite this repository (see [`CITATION.cff`](CITATION.cff)) as well as the underlying open soil archives (**ISRIC WoSIS**, **USDA-NRCS KSSL**), **Copernicus DEM GLO-90**, **ESA WorldCover**, **CHELSA v2.1**, **TerraClimate**, and **SoilGrids 2.0**.
