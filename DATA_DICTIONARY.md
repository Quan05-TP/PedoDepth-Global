# PedoDepth-Global Data Dictionary

This document specifies every dataset table, feature track, censoring flag, native terrain feature, and nested out-of-fold cache distributed in `PedoDepth-Global` v1.0.

---

## 1. Repository Data Layout

```text
data/
├── load_dataset.py                            # Unified loader reassembling all shards cleanly
├── benchmark/                                 # Frozen v1.0 benchmark (41,630 core profiles)
│   ├── bench_train.parquet                    #   26,675 training profiles (42.8 MB, zstd)
│   ├── bench_val.parquet                      #    5,578 validation profiles (9.9 MB, zstd)
│   ├── bench_test.parquet                     #    9,377 held-out test profiles (16.0 MB, zstd)
│   ├── horizon_censoring_sidecar.parquet      #   72,921-row horizon censoring & pit-depth audit (0.75 MB)
│   ├── glo90_native_90m_bench.parquet         #   41,630-row 100%-coverage native 90m GLO-90 terrain (2.8 MB)
│   └── feature_lineage_and_tracks.json        #   Certified feature groups, quarantined cols & CV metadata
├── supplement/                                # Certified >= 25.05 km extra training profiles (31,291 rows)
│   ├── extra_wosis_26k.parquet                #   26,254 WoSIS supplemental profiles (20.9 MB, zstd)
│   └── extra_kssl_5k.parquet                  #    5,037 USDA-NRCS KSSL supplemental profiles (4.2 MB, zstd)
├── nested_caches/                             # Strictly nested OOF auxiliary model predictions
│   ├── nested_teacher_outer_inner.npz         #   Nested GBDT teacher predictions (no val/test bleed)
│   ├── nested_cnn2d_01deg.npz                 #   Nested 0.1° 2D patch CNN embeddings/predictions
│   └── nested_sr_pathb.npz                    #   Nested symbolic-regression physical residual features
└── contributions/                             # Collaborator upload dropzone + CSV/YAML templates
```

---

## 2. Benchmark Splits & Spatial Buffer Integrity

| Split | File | Rows | Role | Minimum Great-Circle Distance to Other Core Splits |
| --- | --- | ---: | --- | --- |
| `train` | `bench_train.parquet` | 26,675 | Core benchmark training | Spatial block-separated from `val` & `test` |
| `val` | `bench_val.parquet` | 5,578 | Hyperparameter tuning & stacking | Frozen (`0` leakage) |
| `test` | `bench_test.parquet` | 9,377 | Held-out final evaluation (481 merged single-cell spatial blocks) | Frozen (`0` leakage) |
| `train_extra_wosis` | `extra_wosis_26k.parquet` | 26,254 | Supplemental global WoSIS training | **`>= 25.05 km`** from all `val` & `test` |
| `train_extra_kssl` | `extra_kssl_5k.parquet` | 5,037 | Supplemental KSSL training | **`>= 25.05 km`** from all `val` & `test` |
| **Total** | **`load_pedodepth()`** | **72,921** | Full unified dataset | **Certified 5-fold `s11r2_cv5_25km` minimum inter-fold clearance = `25.06 km` (`0.0%` violations)** |

### Test Set Geographic Coverage (`n = 9,377`)

| Continent | Test Profiles | Median Frozen $S_{\text{solum}}$ (cm) | Median Pit Depth (cm) | Right-Censored $S$ (%) | Confirmed Continuous $S$ (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Northern America | 6,112 | 104.0 | 152.0 | 45.7% | 41.4% |
| Africa | 2,206 | 100.0 | 118.0 | 74.5% | 22.5% |
| Asia | 441 | 69.0 | 120.0 | 30.8% | 61.5% |
| South America | 331 | 70.0 | 107.0 | 44.7% | 49.6% |
| Europe | 269 | 80.0 | 120.0 | 36.8% | 53.5% |
| Oceania | 18 | 102.0 | 145.0 | 44.4% | 50.0% |
| **Global Test** | **9,377** | **100.0** | **140.0** | **51.5%** | **38.5%** |

---

## 3. Core Identifiers, Targets & Spatial Columns

| Column | Type | Description |
| --- | --- | --- |
| `profile_id` | string | Unique soil profile identifier across all 72,921 rows |
| `split` | string | One of `train`, `val`, `test`, `train_extra_wosis`, `train_extra_kssl` |
| `latitude`, `longitude` | float64 | WGS84 profile coordinates |
| `continent` | string | Continent label (`Northern America`, `Africa`, `Asia`, `Europe`, `South America`, `Oceania`) |
| `A_cm` | float32 | Observed A-horizon thickness (cm); `0.0%` ground-truth ordering violations (`S >= A`) |
| `S_solum_cm` | float32 | Observed solum thickness (cm) |
| `cell_01deg` | string / int | `0.1° × 0.1°` geographic grid cell identifier used for dual-scale evaluation |
| `s11r2_cv5_25km` | int | Certified 5-fold spatial cross-validation fold index (`0..4` on `train`, `-1` elsewhere) with strict `>= 25.06 km` inter-fold clearance |

---

## 4. Horizon Censoring Sidecar (`horizon_censoring_sidecar.parquet`)

> **CRITICAL WARNING:** Sidecar columns are derived from raw horizon descriptions (`C`/`R`/`W` boundary labels and excavation depth). They are strictly for **training loss design (e.g., survival/censoring-aware losses)** and **offline stratified evaluation**. **NEVER pass any sidecar column as an input feature to a predictive model.**

Key columns:
- `S_status_r2`: Refined 5-class solum boundary audit:
  - `confirmed_continuous` — uninterrupted horizon sequence ending cleanly at `C`, `R`, or `W` (`38.54%` of test)
  - `confirmed_interval` — lower boundary confirmed with an unrecorded gap interval (`6.29%` of test)
  - `confirmed_buried` — solum terminates at a buried paleosol (`2Ab`/`2Bb`, `2.32%` of test)
  - `capped_250` — deepest recorded horizon hits the 250 cm truncation cap (`1.34%` of test)
  - `right_censored` — pit excavation ended within the solum before reaching `C`/`R` (`51.50%` of test; `74.52%` in Africa)
  - `unknown` — raw horizon text unavailable (`100%` of `extra_kssl_5k`)
- `A_status_r2`: `confirmed_A` (`99.55%` of test), `right_censored_A` (`0.45%`), `unknown_A`.
- `boundary_master`: Master horizon immediately beneath solum (`C`: `97.85%`, `R`: `1.86%`, `W`: `0.29%` among confirmed test profiles).
- `max_pit_depth_cm`: Maximum excavated depth recorded for the profile.

---

## 5. Native 90 m Copernicus DEM Terrain (`glo90_native_90m_bench.parquet`)

Extracted natively from 90 m Copernicus `GLO-90` Cloud-Optimized GeoTIFFs (AWS Open Data `copernicus-dem-90m`) in local metric tangent-plane coordinates with **100.0% coverage across all 41,630 benchmark profiles across all 6 continents** (`glo90_valid == 1.0`):

- **Local 90 m derivatives**: elevation, metric slope (`tan`, `sin`, `deg`), profile/plan/total curvature, topographic Laplacian (`diff_90m`, used directly in Heimsath 1997 hilltop diffusion benchmarks).
- **Multi-scale catena & relief**: local relief, topographic position index (TPI), and roughness computed across concentric metric windows (`270 m`, `810 m`, `2,430 m`).
- **Hydrologic proxies**: multi-scale slope-area proxies and concavity indicators.

---

## 6. Covariate Feature Families & Certified Tracks (`feature_lineage_and_tracks.json`)

The 940+ covariates in the master shards span 8 major Earth-system domains:

1. **Climate (`T`, `P`, Seasonality & Water Balance)**: CHELSA v2.1 Bioclim (`bio01..bio19`), CRU TS temperature & precipitation, TerraClimate (`PET`, `AET`, `def`, `soil`, `q`, `pdsi`), Köppen-Geiger climate zones, aridity index, and Norton (2014) Arrhenius weathering energy proxies.
2. **Topography & Geomorphology**: MERIT-Hydro / EarthEnv 90 m–1 km geomorphometrics, `0.1°` patch topographic distribution moments, and the 18 native 90 m `GLO-90` catena features.
3. **Land Cover & Vegetation (`L`)**: Exact 8-class closed ESA WorldCover 10 m area fractions at `0.1°` (`Tree_10`, `Shrub_20`, `Grass_30`, `Crop_40`, `Built_50`, `Bare_60`, `Snow_70`, `Water_80` + Wetlands/Moss summing to `1.000`), point WorldCover class, MODIS NDVI/EVI/NPP/LAI seasonal harmonics, and ESA CCI 2015 land cover (QA-verified `100.0%` legal codes).
4. **Erosion & Geomorphic Forcing (`E`)**: GloSEM RUSLE soil erosion (`erosion_glosem`), R-factor rainfall erosivity, LS-factor slope-length, drainage density, and hillslope diffusion curvature.
5. **Lithology & Geology**: GLiM global lithological classes, Pelletier (2016) soil/sedimentary deposit depth & upland/lowland geomorphology, global regolith depth, and depth-to-bedrock priors.
6. **Legacy Soil Maps (Separated from Pure Exogenous Track)**: SoilGrids 2.0 physicochemical properties across standard depths (`bdod`, `cec`, `cfvo`, `clay`, `nitrogen`, `ocd`, `phh2o`, `sand`, `silt`, `soc`) and OpenLandMap soil order probabilities.
7. **2D `0.1°` Patch Embeddings & Nested Auxiliaries**: Strictly out-of-fold 2D patch CNN features (`nested_cnn2d_01deg.npz`), nested teacher predictions (`nested_teacher_outer_inner.npz`), and symbolic regression physical terms (`nested_sr_pathb.npz`).
8. **Quarantined Columns (Automatically Excluded by Certified Tracks)**:
   During Codex Round-1 QA (`results/diagnostics/qa_and_censoring_report.json`), bilinear-corrupted categorical rasters were detected and **quarantined out of all certified feature tracks**:
   - `olm_esacci_lc_1992` (`25.01%` legal codes), `olm_hilda_1960` (`38.56%`), `olm_hilda_2015` (`32.71%`), and their derived change flags (`lc_changed_1992_2015*`, `hilda_changed_1960_2015*`).

### Track Keys Inside `feature_lineage_and_tracks.json`

- `S11R2_Full_Clean` (`859` features): **Primary certified benchmark track** — zero Stage-9 OOF covariates, zero quarantined rasters, zero sidecar leakage.
- `S11R2_Full_WithS9OOB` (`862` features): Full deployable bridge track including legacy Stage-9 OOF covariates.
- `S11R2_TrueNoCoords` (`854` features): Full clean track with all explicit/implicit geographic coordinate encodings removed (`P3`).
- `S11R2_GlobalUniform` (`599` features): Uniform global covariates without regional survey density proxies (`P2`).
- `S11R2_PureExogenous` (`452` features): Climate + terrain + satellite + lithology only (`P1`, excludes SoilGrids, legacy soil maps, and coordinates).
- `C_GEO_WHITELIST` (`27` features): Strict geographic/geological control whitelist used for four-factor `(T, P, L, E)` Shapley, LOFO, ALE, and DML attribution.
- `explicit_cats` (`45` features), `quarantined_cols` (`7` features), and `lineage` (per-feature source mapping).
