# Contributing to PedoDepth-Global

Thank you for helping build the open global benchmark for **A-horizon ($A_{\text{cm}}$)** and **solum ($S_{\text{solum}}$)** soil thickness!

Whether you are contributing **new field soil-profile observations** or **new modeling architectures / physical priors**, this guide ensures every addition remains **spatially leak-free, physically consistent, and scientifically auditable**.

---

## 1. Contributing New Soil Profile Datasets (Field Data)

New measured soil profiles are the highest-leverage way to reduce global sampling bias (especially across **South America, Africa, Asia, Oceania, boreal permafrost, and high-relief mountain belts**).

### Directory Convention

Create one self-contained folder under `data/contributions/`:

```text
data/contributions/<YYYY>_<institution_or_author>_<region_or_survey>/
├── profiles.csv        # (or profiles.parquet) — see required schema below
└── metadata.yaml       # dataset provenance, protocol, license & citation
```

Templates are provided at:
- [`data/contributions/TEMPLATE_profiles.csv`](data/contributions/TEMPLATE_profiles.csv)
- [`data/contributions/TEMPLATE_metadata.yaml`](data/contributions/TEMPLATE_metadata.yaml)

### Required & Strongly Recommended Columns

| Column | Required? | Type & Unit | Constraints / Notes |
| --- | :---: | --- | --- |
| `profile_id` | **Yes** | string | Globally unique ID (prefix with survey code, e.g. `EU2026_0001`). |
| `latitude` | **Yes** | float64 (°N) | WGS84 `[-90, 90]`, avoid truncated `0.1°` centroids if exact GPS exists. |
| `longitude` | **Yes** | float64 (°E) | WGS84 `[-180, 180]`. |
| `A_cm` | **≥ 1 target** | float32 (cm) | Lower depth of continuous topsoil A-horizon `(0, 250]`. Leave empty (`NaN`) if unmeasured. |
| `S_solum_cm` | **≥ 1 target** | float32 (cm) | Solum thickness `(0, 500]`; **must satisfy `S_solum_cm >= A_cm`**. |
| `max_pit_depth_cm` | Recommended | float32 (cm) | Total excavated / augered pit depth (`>= S_solum_cm`). |
| `S_boundary_status` | **Strongly Recommended** | enum string | **Critical for censoring science!** One of: `confirmed_CR`, `confirmed_continuous`, `confirmed_interval`, `right_censored`, `capped_250`, `buried_2Ab`, `confirmed_buried`, `unknown`. |
| `A_boundary_status` | Recommended | enum string | `confirmed_A`, `right_censored_A`, `unknown_A`. |
| `survey_year` | Recommended | int | Year of field observation (e.g., `2024`). |
| `source_survey` | Recommended | string | Institutional or project survey name. |
| `coord_precision_m` | Optional | float32 (m) | GPS / survey coordinate uncertainty in meters. |
| `land_use_field` | Optional | string | Field-observed land cover / management (e.g., `cropland`, `forest`, `urban_sealed`). |
| `notes` | Optional | string | Free-text pedological notes (e.g., lithic contact, duripan, buried paleosol). |

> **Why `S_boundary_status` matters:** In legacy global compilations (WoSIS/KSSL), **51.5% of test solum profiles are right-censored** (pit excavation stopped inside a B-horizon before reaching C or R). Recording whether your pit actually reached parent material (`confirmed_CR` / `confirmed_continuous`) or stopped early (`right_censored`) prevents survival bias from corrupting global weathering models.

### Local Pre-Submission Validation

Before opening a Pull Request, run the automated validator from the repository root:

```bash
python src/validation/validate_contribution.py \
    data/contributions/<your_folder>/profiles.csv \
    --metadata data/contributions/<your_folder>/metadata.yaml
```

The validator checks:
1. Required schema & unique `profile_id`s
2. Valid WGS84 coordinates & Null Island `(0, 0)` warning
3. Physical bounds (`0 < A <= 250`, `0 < S <= 500`, **`S_solum_cm >= A_cm`**)
4. Legal `S_boundary_status` enum values
5. **Exact float64 spherical great-circle distance clearance** against frozen `bench_val` (`5,578` rows) and `bench_test` (`9,377` rows)

### Strict `>= 25.00 km` Spatial Leakage Buffer Policy

- Frozen `bench_val.parquet` and `bench_test.parquet` are **immutable**.
- Any contributed observation lying **`>= 25.00 km`** from all frozen validation and test profiles is automatically eligible for benchmark training expansion (`train_extra_*`).
- Contributed observations lying **`< 25.00 km`** from frozen val/test are **still welcome** (they are valuable for independent regional validation and future benchmark v2 releases!), but the pipeline automatically excludes them from v1 benchmark training folds to preserve strict spatial independence.

### Opening Your Data Pull Request

1. Fork `Quan05-TP/PedoDepth-Global` and create a branch (`git checkout -b data/<YYYY>-<lab>-<region>`).
2. Add your folder under `data/contributions/` (keep individual files `< 50 MB`; split larger tables into `zstd`-compressed Parquet shards).
3. Open a Pull Request using the **Data Contribution** PR template.
4. GitHub Actions (`.github/workflows/validate_contribution.yml`) automatically runs the validator on every changed CSV/Parquet file and reports pass/fail status directly on your PR.

---

## 2. Contributing New Models, Features, or Physics Priors

To submit a new benchmark result to `results/leaderboards/`, every candidate model **MUST** follow the PedoDepth-Global Fair Evaluation Protocol:

1. **Frozen Splits Only:** Train on `bench_train` (+ optionally `extra_wosis_26k` / `extra_kssl_5k`, which are certified `>= 25.05 km` from val/test). Tune hyperparameters strictly on `bench_val` or the certified 5-fold `>= 25 km` spatial CV (`s11r2_cv5_25km`). Never touch `bench_test` during training, feature selection, or model selection.
2. **Track Hygiene:** Explicitly declare whether your model uses:
   - **Pure Clean Track (`S11R2_Full_Clean`, 859 features)**: zero Stage-9 OOF covariates, zero quarantined corrupted rasters (`olm_esacci_lc_1992`, `olm_hilda_1960`, `olm_hilda_2015`), and strictly nested out-of-fold auxiliary features.
   - **Deployable Bridge Track (`S11R2_Full_WithS9OOB`, 862 features)**: includes legacy Stage-9 OOF covariates.
   - **Pure Exogenous Track (`S11R2_PureExogenous`, 452 features)**: climate + terrain + satellite + lithology only (no legacy soil maps or spatial coordinates).
3. **Physical Ordering:** Predictions must enforce $S_{\text{solum}} \ge A$ (`0.0%` violation rate).
4. **Full Dual-Scale Metrics + Uncertainty:** Report single-point $R^2$, RMSE, $0.1^\circ$ raw grid $R^2$, $0.1^\circ$ disattenuated TRUE grid $R^2$, and 2,500× paired single-block bootstrap 95% confidence intervals against `H0_PtHuber` / `Final_Clean_MultiArch_PreRegRK`.
5. **No Sidecar Leakage:** Columns in `horizon_censoring_sidecar.parquet` are strictly for training loss design and stratified offline evaluation—**never** pass them as model input features.

---

## 3. Code of Conduct & Licensing

- All code contributions are licensed under **MIT**.
- Contributed soil datasets must declare an explicit open data license (e.g., **CC-BY-4.0**, **CC0-1.0**, or **Public Domain / US Gov**) in `metadata.yaml` and confirm contributor authorization to redistribute coordinates and horizon depths.
