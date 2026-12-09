# PedoDepth-Global Source Code (`src/`)

All algorithms are organized sequentially into four modular stages matching the end-to-end research pipeline.

## Directory Structure

| Stage | Directory | Scripts | Purpose |
| --- | --- | --- | --- |
| **1. Data & Feature Pipeline** | `src/data_pipeline/` | `00a`–`00d`, `01`–`03` | Profile expansion (`>= 25 km` buffer), Earth-system covariate extraction, `0.1°` 2D patch extraction, physics features, Round-2 QA & horizon-censoring sidecar (`01`), native 90 m Copernicus `GLO-90` COG metric terrain extraction (`02`), and GitHub release sharding (`03`). |
| **2. Predictive Models** | `src/models/` | `00`, `01`–`03` | 2D Patch CNN + TabM Multi-Task baseline (`00`), Round-1 dual-scale Huber & OOF residual kriging (`01`), Round-2 controlled TabM ablation suite (`H0/H1/C1/B1/B2/B3/T1/P1-P3`) (`02`), and final `GLO-90` + Multi-Architecture Fusion (`TabM + CatBoost + XGBoost` + pre-registered OOF RK) (`03`). |
| **3. Attribution & Physics** | `src/attribution/` | `01`–`05` | 16-subset Shapley + LOFO + 1D/2D ALE + PySR/symbolic discovery (`01`), exact 8-class WorldCover closure swaps (`02`), exact-WC ALE/SR/DML disjoint refit (`03`), head-to-head Symbolic Regression vs Heimsath (1997) & Norton (2014) physics benchmark (`04`), and impervious built-up sealing sensitivity audit (`05`). |
| **4. Collaborator Validation** | `src/validation/` | `validate_contribution.py` | Standalone CLI + GitHub Actions CI validator checking schema, WGS84 bounds, `S >= A`, censoring enum, metadata YAML, and exact float64 `>= 25.00 km` spherical clearance against frozen `bench_val`/`bench_test`. |

## Path Configuration Note

The training/attribution scripts (`src/data_pipeline/`, `src/models/`, `src/attribution/`) preserve their exact server execution layout (`/root/autodl-tmp/na_a_gemini_20261126/...`) for 100% bit-level audit traceability against `docs/audits/codex_round*.md`. To rerun any script locally on the released repository shards:

1. Load the exact unified master table directly via `from data.load_dataset import load_pedodepth` (which reconstructs the exact `72,921 × 966` table in ~2 seconds), or
2. Point the script's top-level `ROOT` / `OUT` path constants to your local working directory containing the unpacked shards and `data/nested_caches/`.
