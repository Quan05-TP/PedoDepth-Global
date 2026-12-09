# Independent Methodological & Statistical Audit Trails

To prevent spatial leakage, silent covariate corruption, optimistic test-set tuning, and unsupported causal interpretations, every major research stage of **PedoDepth-Global** underwent independent line-by-line code and statistical auditing (`GPT-6.2-Astra xhigh`). All four audit reports are archived here verbatim (with local machine prefixes normalized to repository-relative paths):

| Round | Audit Report | Key Defects Caught & Resolved |
| :---: | :--- | :--- |
| **Round 1** | [`codex_round1_critique.md`](codex_round1_critique.md) | Audited Stage-10/11 splits, detected bilinear-corrupted categorical rasters (`olm_esacci_lc_1992`, `olm_hilda_1960/2015`), exposed `51.5%` test S-layer right-censoring, and mandated nested OOF pipelines + single-block bootstrap CIs. |
| **Round 2** | [`codex_round2_critique.md`](codex_round2_critique.md) | Audited Round-2 GPU ablation suite (`H0/H1/C1/B1/B2/B3/T1/P1-P3`), certified `>= 25.06 km` 5-fold CV hygiene, verified 100% native 90 m `GLO-90` extraction, and validated pre-registered OOF RK + multi-architecture fusion. |
| **Round 3** | [`codex_round3_critique.md`](codex_round3_critique.md) | Audited four-factor `(T, P, L, E)` 16-subset Shapley, LOFO, ALE & Symbolic Regression; identified approximate WorldCover closure and verified the exact 8-class closed WorldCover refit (`src/attribution/02_*`, `03_*`). |
| **Round 4** | [`codex_round4_sr_vs_physics_critique.md`](codex_round4_sr_vs_physics_critique.md) | Audited the head-to-head Symbolic Regression vs. Heimsath (1997) & Norton (2014) Arrhenius weathering benchmark across Global A, Global S, and Confirmed-CR Hillslope domains (`src/attribution/04_*`). |
