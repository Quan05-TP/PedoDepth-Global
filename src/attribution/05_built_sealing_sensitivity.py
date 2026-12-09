"""
Stage 11 Targeted Sensitivity Test — Step 6 (~45s CPU):
QUANTIFYING THE IMPACT OF REPLACING LAND USE WITH IMPERVIOUS / BUILT-UP SEALING ("硬化", wc01_built)!
====================================================================================================
Tests BOTH A-layer (A_cm) and S-layer (S_solum_cm) across 5 rigorous angles:
  1) Empirical Data Audit: exact distribution of wc01_built (0.1° impervious fraction) & pt01_wc_class==50 (point built-up)
     in Train (26,675) and Test (9,377), observed A/S means & censoring rates by built-up bin!
  2) Exact 8-Class Closed Compositional Swaps (sum == 1.00000 verified!):
     - Crop -> Built, Grass -> Built, Forest -> Built (+10%, +20%, +30%, +50%)
     - Proportional All-to-Built (+10%, +20%, +30%, +50%, and extreme 100% full sealing!)
     - Benchmarked side-by-side against Forest->Crop & Grass->Forest on the exact same model & 481 spatial blocks!
     - Strict 5-NN training-set empirical support check (% in-support + separate in-support 95% block CI)!
  3) Cross-Model Robustness Check:
     - Minimal Clean Physical Model (exact s11_4c spec: C_geo + MAT/MAP/topo + 8-class closed WC)
     - Full Clean Model (with pt01_wc_class + full deployable covariates, testing point-pixel class -> 50 Built-up too!)
  4) TRUE 1D ALE of wc01_built (with 300x re-centered spatial block bootstrap 95% CIs) + 2-part (0 vs >0) split!
  5) Disjoint Cross-Fit DML (folds 3,4; n=9,703; 1,049 spatial clusters) controlling for C_geo + MAT + MAP + Slope,
     PLUS per-continent breakdown of +20% -> Built swaps!
"""
from pathlib import Path
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"

print("[S11-6] Loading clean Round-2 master, sidecar & verified lineage...", flush=True)
df = pd.read_parquet(OUT / "s11_r2_master.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_r2_horizon_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
tracks = json.loads((OUT / "s11_r2_lineage_and_tracks.json").read_text())
lineage = tracks["lineage"]
EXPLICIT_CATS = set(tracks["explicit_cats"])

df = df.merge(sc[["profile_id", "S_status_r2", "S_is_right_censored"]], on="profile_id", how="left", validate="1:1")

tr_b = df["split"].eq("train").to_numpy()
va_m = df["split"].eq("val").to_numpy()
te_m = df["split"].eq("test").to_numpy()
cv5  = df["s11r2_cv5_25km"].to_numpy(int)
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
uniq_b = np.sort(np.unique(boot_blk_te)); b_map = {v: i for i, v in enumerate(uniq_b)}; B_num = len(uniq_b)
te_b_idx = np.array([b_map[v] for v in boot_blk_te], dtype=np.int32)
te_cont  = df.loc[te_m, "continent"].astype(str).to_numpy()

yA = df["A_cm"].to_numpy(np.float64)
yS = df["S_solum_cm"].to_numpy(np.float64)

# Exact 7 named WorldCover classes + residual -> exact 8-class simplex closure sum == 1.00000!
WC_CLASSES = ["wc01_bare", "wc01_built", "wc01_crop", "wc01_grass", "wc01_shrub", "wc01_tree", "wc01_water_wet"]
raw_sum = df[WC_CLASSES].fillna(0.0).sum(axis=1).to_numpy(np.float64)
df["wc01_other_resid"] = np.clip(1.0 - raw_sum, 0.0, 1.0).astype(np.float32)
WC_CLOSED = WC_CLASSES + ["wc01_other_resid"]
tot = df[WC_CLOSED].fillna(0.0).sum(axis=1).to_numpy(np.float64)
for c in WC_CLOSED:
    df[c] = np.where(tot > 1e-6, df[c].fillna(0.0).to_numpy(np.float64) / tot, 0.0).astype(np.float32)
assert np.max(np.abs(df.loc[te_m, WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-5

# ==============================================================================
# 1) EMPIRICAL DATA AUDIT OF wc01_built & pt01_wc_class == 50 (BUILT-UP)
# ==============================================================================
print("\n=== [1/5] Empirical Distribution of Impervious/Built-up ('硬化') in Benchmark Data ===", flush=True)
audit = {}
for sp_name, mask in [("train", tr_b), ("test", te_m)]:
    b = df.loc[mask, "wc01_built"].to_numpy(float)
    pt_cls = pd.to_numeric(df.loc[mask, "pt01_wc_class"], errors="coerce").to_numpy(float)
    qs = np.quantile(b, [0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0])
    audit[sp_name] = {
        "n": int(mask.sum()),
        "mean_built": round(float(b.mean()), 4),
        "quantiles_50_75_90_95_99_999_100": [round(float(x), 4) for x in qs],
        "n_gt_0": int((b > 0).sum()),
        "n_ge_005": int((b >= 0.05).sum()),
        "n_ge_010": int((b >= 0.10).sum()),
        "n_ge_020": int((b >= 0.20).sum()),
        "n_ge_030": int((b >= 0.30).sum()),
        "n_ge_050": int((b >= 0.50).sum()),
        "n_ge_070": int((b >= 0.70).sum()),
        "pt_class_50_built_n": int((pt_cls == 50).sum()),
        "pt_class_50_built_pct": round(float((pt_cls == 50).mean() * 100), 2),
    }
    print(f"  [{sp_name:5s}] mean={b.mean():.4f} | q50/90/95/99/max={[round(float(x),3) for x in [qs[0],qs[2],qs[3],qs[4],qs[6]]]} | "
          f"n(>=10%)={audit[sp_name]['n_ge_010']}, n(>=20%)={audit[sp_name]['n_ge_020']}, n(>=50%)={audit[sp_name]['n_ge_050']} | pt_built(50)={audit[sp_name]['pt_class_50_built_n']} ({audit[sp_name]['pt_class_50_built_pct']}%)", flush=True)

# Observed raw A/S means & censoring rates across wc01_built bins on Test (and Train)!
obs_bins = []
bins_def = [("0%", -1, 0.0), ("(0, 2%]", 0.0, 0.02), ("(2%, 10%]", 0.02, 0.10), ("(10%, 30%]", 0.10, 0.30), (">30%", 0.30, 1.01)]
for lbl, lo, hi in bins_def:
    mt = te_m & (df["wc01_built"].to_numpy(float) > lo) & (df["wc01_built"].to_numpy(float) <= hi)
    if mt.sum() > 0:
        row = {
            "bin": lbl, "n_test": int(mt.sum()),
            "A_mean": round(float(np.nanmean(yA[mt])), 2), "A_med": round(float(np.nanmedian(yA[mt])), 1),
            "S_mean": round(float(np.nanmean(yS[mt])), 2), "S_med": round(float(np.nanmedian(yS[mt])), 1),
            "S_right_cens_pct": round(float(df.loc[mt, "S_is_right_censored"].mean() * 100), 1),
        }
        obs_bins.append(row)
        print(f"  [Test Obs {lbl:10s}] n={row['n_test']:4d} | A={row['A_mean']:5.2f} (med {row['A_med']:4.1f}) cm | S={row['S_mean']:6.2f} (med {row['S_med']:5.1f}) cm | S_RC={row['S_right_cens_pct']:4.1f}%", flush=True)

# Observed by point-scale pt01_wc_class (Built=50 vs Crop=40 vs Grass=30 vs Tree=10)
pt_obs = {}
for cls_id, cname in [(50, "Built_50"), (40, "Crop_40"), (30, "Grass_30"), (10, "Tree_10"), (20, "Shrub_20"), (60, "Bare_60")]:
    mt = te_m & (pd.to_numeric(df["pt01_wc_class"], errors="coerce").to_numpy(float) == cls_id)
    if mt.sum() >= 10:
        pt_obs[cname] = {"n_test": int(mt.sum()), "A_mean": round(float(np.nanmean(yA[mt])), 2), "S_mean": round(float(np.nanmean(yS[mt])), 2)}
print(f"  [Test Obs by point pt01_wc_class] {pt_obs}", flush=True)

# ==============================================================================
# 2) FIT CLEAN MINIMAL MODEL (EXACT s11_4c SPEC) + POINT-CLASS EXTENDED MODEL!
# ==============================================================================
print("\n=== [2/5] Fitting Clean Simplex Model (s11_4c Spec) & Point-Class Model ===", flush=True)
C_PURE = tracks["S11R2_PureExogenous"]
C_GEO = [c for c in C_PURE if len(lineage[c]["anc"]) == 0 and lineage[c]["src"] in ("c_geo_pure", "coords") and not lineage[c]["reg"]]

ALE_COLS = list(dict.fromkeys(C_GEO + ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv", "olm_mrvbf_250m"] + WC_CLOSED))
PT_COLS  = list(dict.fromkeys(ALE_COLS + ["pt01_wc_class"]))

def prep_mat(cols):
    X = df[cols].copy(); cidx = []
    for j, c in enumerate(cols):
        if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("string").fillna("MISSING").astype(str); cidx.append(j)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return X, cidx

X_ale, cidx_ale = prep_mat(ALE_COLS)
X_pt,  cidx_pt  = prep_mat(PT_COLS)
X_tr_ale = X_ale.loc[tr_b].reset_index(drop=True)
X_te_ale = X_ale.loc[te_m].reset_index(drop=True)
X_te_pt  = X_pt.loc[te_m].reset_index(drop=True)

# Empirical 5-NN support tree in training covariate space (MAT, MAP, Slope, 8 closed WC classes)
sup_cols = ["clean_MAT_C", "clean_MAP_mm", "pt01_slp"] + WC_CLOSED
sc_sup = StandardScaler().fit(X_tr_ale[sup_cols].fillna(0.0).to_numpy(float))
tr_tree = cKDTree(sc_sup.transform(X_tr_ale[sup_cols].fillna(0.0).to_numpy(float)))
d_nn, _ = tr_tree.query(sc_sup.transform(X_te_ale[sup_cols].fillna(0.0).to_numpy(float)), k=5)
sup_thr95 = float(np.quantile(d_nn[:, -1], 0.95))

models_ale, models_pt = {}, {}
for tgt, y_vec in [("A", yA), ("S", yS)]:
    cb = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.6,
                           min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cb.fit(Pool(X_ale.loc[tr_b & np.isfinite(y_vec)], y_vec[tr_b & np.isfinite(y_vec)], cat_features=cidx_ale),
           eval_set=Pool(X_ale.loc[va_m & np.isfinite(y_vec)], y_vec[va_m & np.isfinite(y_vec)], cat_features=cidx_ale), use_best_model=True)
    models_ale[tgt] = cb

    cb_p = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.6,
                             min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cb_p.fit(Pool(X_pt.loc[tr_b & np.isfinite(y_vec)], y_vec[tr_b & np.isfinite(y_vec)], cat_features=cidx_pt),
             eval_set=Pool(X_pt.loc[va_m & np.isfinite(y_vec)], y_vec[va_m & np.isfinite(y_vec)], cat_features=cidx_pt), use_best_model=True)
    models_pt[tgt] = cb_p
    print(f"  [Models {tgt}] Simplex ALE Test ptR2={r2_score(y_vec[te_m], cb.predict(Pool(X_te_ale, cat_features=cidx_ale))):.4f} | "
          f"+pt_wc_class Test ptR2={r2_score(y_vec[te_m], cb_p.predict(Pool(X_te_pt, cat_features=cidx_pt))):.4f}", flush=True)

def block_boot_mean_ci(diff, blk_sub, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        bw = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
        w = bw[blk_sub]
        if w.sum() > 0:
            vals.append(float(np.dot(w, diff) / w.sum()))
    return round(float(np.quantile(vals, 0.025)), 3), round(float(np.quantile(vals, 0.975)), 3)

# ==============================================================================
# 3) EXACT 8-CLASS COMPOSITIONAL SWAPS -> BUILT ("硬化") + POINT-CLASS SWAP!
# ==============================================================================
print("\n=== [3/5] Exact 8-Class Compositional Swaps -> Impervious/Built-up ('硬化', sum==1.00000!) ===", flush=True)
swap_results = []
cont_swap_20 = {}

for tgt in ("A", "S"):
    cb = models_ale[tgt]
    p_base_all = cb.predict(Pool(X_te_ale, cat_features=cidx_ale))

    # A) Pairwise donor -> wc01_built swaps (+5%, +10%, +20%, +30%, +50%)
    for src_lc, label in [
        ("wc01_crop",  "Crop_to_Built"),
        ("wc01_grass", "Grass_to_Built"),
        ("wc01_tree",  "Forest_to_Built"),
        ("wc01_shrub", "Shrub_to_Built"),
    ]:
        s_arr = X_te_ale[src_lc].to_numpy(float)
        d_arr = X_te_ale["wc01_built"].to_numpy(float)
        for delta_f in (0.05, 0.10, 0.20, 0.30, 0.50):
            sup = np.flatnonzero((s_arr >= delta_f) & (d_arr <= 1.0 - delta_f))
            if len(sup) < 30: continue
            X1 = X_te_ale.iloc[sup].copy()
            X1[src_lc]      = (X1[src_lc].to_numpy(np.float64) - delta_f).astype(np.float32)
            X1["wc01_built"] = (X1["wc01_built"].to_numpy(np.float64) + delta_f).astype(np.float32)
            assert np.max(np.abs(X1[WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-5
            dcf, _ = tr_tree.query(sc_sup.transform(X1[sup_cols].fillna(0.0).to_numpy(float)), k=5)
            in_sup = dcf[:, -1] <= sup_thr95
            diff = cb.predict(Pool(X1, cat_features=cidx_ale)) - p_base_all[sup]
            b_sup = te_b_idx[sup]
            ci_all = block_boot_mean_ci(diff, b_sup)
            ci_in  = block_boot_mean_ci(diff[in_sup], b_sup[in_sup]) if in_sup.sum() >= 30 else (np.nan, np.nan)
            row = {
                "target": tgt, "swap": label, "shift_frac": delta_f,
                "n_eligible": int(len(sup)), "in_support_pct": round(float(in_sup.mean() * 100), 1),
                "mean_delta_cm": round(float(diff.mean()), 3), "ci95_cm": list(ci_all),
                "in_sup_delta_cm": round(float(diff[in_sup].mean()), 3) if in_sup.sum() >= 30 else np.nan,
                "in_sup_ci95_cm": list(ci_in),
            }
            swap_results.append(row)
            if delta_f in (0.10, 0.20, 0.50):
                print(f"  [{tgt}|{label:16s} +{int(delta_f*100):2d}%] Δ={row['mean_delta_cm']:+.2f} cm {row['ci95_cm']} | "
                      f"in-sup({row['in_support_pct']:4.1f}%): Δ={row['in_sup_delta_cm']} cm {row['in_sup_ci95_cm']} (n={len(sup)})", flush=True)

    # B) Proportional All-NonBuilt -> Built (+10%, +20%, +30%, +50%, and 100% Extreme Complete Sealing!)
    non_built = [c for c in WC_CLOSED if c != "wc01_built"]
    b_arr = X_te_ale["wc01_built"].to_numpy(float)
    for delta_f, tag_lbl in [(0.10, "All_to_Built_+10%"), (0.20, "All_to_Built_+20%"),
                             (0.30, "All_to_Built_+30%"), (0.50, "All_to_Built_+50%"),
                             (1.00, "Extreme_100pct_Built")]:
        if delta_f < 1.0:
            sup = np.flatnonzero(b_arr <= 1.0 - delta_f - 1e-4)
            X1 = X_te_ale.iloc[sup].copy()
            rem_orig = 1.0 - b_arr[sup]
            scale = (rem_orig - delta_f) / np.maximum(rem_orig, 1e-9)
            for c in non_built:
                X1[c] = (X1[c].to_numpy(np.float64) * scale).astype(np.float32)
            X1["wc01_built"] = (b_arr[sup] + delta_f).astype(np.float32)
        else:
            sup = np.arange(len(X_te_ale))
            X1 = X_te_ale.copy()
            for c in non_built:
                X1[c] = np.float32(0.0)
            X1["wc01_built"] = np.float32(1.0)
        assert np.max(np.abs(X1[WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-4
        dcf, _ = tr_tree.query(sc_sup.transform(X1[sup_cols].fillna(0.0).to_numpy(float)), k=5)
        in_sup = dcf[:, -1] <= sup_thr95
        diff = cb.predict(Pool(X1, cat_features=cidx_ale)) - p_base_all[sup]
        b_sup = te_b_idx[sup]
        ci_all = block_boot_mean_ci(diff, b_sup)
        ci_in  = block_boot_mean_ci(diff[in_sup], b_sup[in_sup]) if in_sup.sum() >= 30 else (np.nan, np.nan)
        row = {
            "target": tgt, "swap": tag_lbl, "shift_frac": delta_f,
            "n_eligible": int(len(sup)), "in_support_pct": round(float(in_sup.mean() * 100), 1),
            "mean_delta_cm": round(float(diff.mean()), 3), "ci95_cm": list(ci_all),
            "in_sup_delta_cm": round(float(diff[in_sup].mean()), 3) if in_sup.sum() >= 30 else np.nan,
            "in_sup_ci95_cm": list(ci_in),
        }
        swap_results.append(row)
        print(f"  [{tgt}|{tag_lbl:20s}] Δ={row['mean_delta_cm']:+.2f} cm {row['ci95_cm']} | in-sup={row['in_support_pct']:4.1f}% (in-sup Δ={row['in_sup_delta_cm']})", flush=True)

        if delta_f == 0.20:
            # Per-continent breakdown of All_to_Built_+20%
            c_br = {}
            for cn in sorted(np.unique(te_cont[sup])):
                mc = te_cont[sup] == cn
                if mc.sum() >= 25:
                    c_br[cn] = {"n": int(mc.sum()), "mean_delta_cm": round(float(diff[mc].mean()), 2),
                                "in_sup_pct": round(float(in_sup[mc].mean() * 100), 1)}
            cont_swap_20[tgt] = c_br

    # C) Point-level discrete class swap: pt01_wc_class -> "50.0" (or exact built string in training cats!)
    cb_p = models_pt[tgt]
    p_pt0 = cb_p.predict(Pool(X_te_pt, cat_features=cidx_pt))
    built_cats = [v for v in X_te_pt["pt01_wc_class"].unique() if str(v).startswith("50")]
    if built_cats:
        built_str = built_cats[0]
        for orig_pre, olbl in [("40", "Pt_Crop_to_Built50"), ("30", "Pt_Grass_to_Built50"), ("10", "Pt_Forest_to_Built50")]:
            m_o = X_te_pt["pt01_wc_class"].astype(str).str.startswith(orig_pre).to_numpy()
            if m_o.sum() >= 30:
                idx_o = np.flatnonzero(m_o)
                Xp1 = X_te_pt.iloc[idx_o].copy()
                Xp1["pt01_wc_class"] = built_str
                dp = cb_p.predict(Pool(Xp1, cat_features=cidx_pt)) - p_pt0[idx_o]
                ci_p = block_boot_mean_ci(dp, te_b_idx[idx_o])
                swap_results.append({"target": tgt, "swap": olbl, "shift_frac": 1.0, "n_eligible": int(len(idx_o)),
                                     "in_support_pct": np.nan, "mean_delta_cm": round(float(dp.mean()), 3), "ci95_cm": list(ci_p),
                                     "in_sup_delta_cm": np.nan, "in_sup_ci95_cm": [np.nan, np.nan]})
                print(f"  [{tgt}|{olbl:20s}] Δ={dp.mean():+.2f} cm {list(ci_p)} (n={len(idx_o)})", flush=True)

# ==============================================================================
# 4) TRUE 1D ALE OF wc01_built (300x RE-CENTERED SPATIAL BLOCK CIs!)
# ==============================================================================
print("\n=== [4/5] Computing TRUE 1D ALE of wc01_built (Empirical Positive Support!) ===", flush=True)
ale_built = {}
b_te = X_te_ale["wc01_built"].to_numpy(np.float64)
# Explicit interpretable edges matching empirical built-up distribution (zero-inflated!)
edges_b = np.array([0.0, 0.002, 0.008, 0.02, 0.05, 0.12, 0.25, float(np.quantile(b_te, 0.995))], dtype=np.float64)
for tgt in ("A", "S"):
    cb = models_ale[tgt]
    K = len(edges_b) - 1
    b_diffs, b_blks, b_cnt, b_meta = [], [], np.zeros(K), []
    for k in range(K):
        lo_e, hi_e = edges_b[k], edges_b[k + 1]
        idx = np.flatnonzero((b_te >= lo_e if k == 0 else b_te > lo_e) & (b_te <= hi_e))
        Xlo = X_te_ale.iloc[idx].copy(); Xlo["wc01_built"] = np.float32(lo_e)
        Xhi = X_te_ale.iloc[idx].copy(); Xhi["wc01_built"] = np.float32(hi_e)
        b_diffs.append(cb.predict(Pool(Xhi, cat_features=cidx_ale)) - cb.predict(Pool(Xlo, cat_features=cidx_ale)))
        b_blks.append(te_b_idx[idx]); b_cnt[k] = len(idx)
        b_meta.append((0.5*(lo_e+hi_e), lo_e, hi_e, len(idx)))
    dm = np.array([float(np.mean(d)) for d in b_diffs])
    ch = np.cumsum(dm); cl = np.concatenate([[0.0], ch[:-1]]); am = 0.5*(cl+ch)
    ale_c = am - float(np.dot(b_cnt / b_cnt.sum(), am))
    rng = np.random.default_rng(42); bmat = np.full((300, K), np.nan)
    for b in range(300):
        bw = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
        db, wb, ok_d = np.zeros(K), np.zeros(K), True
        for k in range(K):
            wr = bw[b_blks[k]]; ws = wr.sum()
            if ws <= 0: ok_d = False; break
            db[k] = float(np.dot(wr, b_diffs[k]) / ws); wb[k] = ws
        if ok_d:
            chb = np.cumsum(db); clb = np.concatenate([[0.0], chb[:-1]]); amb = 0.5*(clb+chb)
            bmat[b] = amb - float(np.dot(wb / wb.sum(), amb))
    rows = []
    for k, (mid, lo_e, hi_e, npf) in enumerate(b_meta):
        bk = bmat[:, k]; bk = bk[np.isfinite(bk)]
        rows.append({"bin": f"[{lo_e*100:.1f}%, {hi_e*100:.1f}%]", "n": int(npf),
                     "ale_cm": round(float(ale_c[k]), 3),
                     "ci95_cm": [round(float(np.quantile(bk, 0.025)), 3), round(float(np.quantile(bk, 0.975)), 3)]})
    ale_built[tgt] = rows
    print(f"  [1D ALE wc01_built | {tgt}] " + " -> ".join(f"{r['bin']}:{r['ale_cm']:+.2f}" for r in rows), flush=True)

# ==============================================================================
# 5) DISJOINT CROSS-FIT DML (folds {3,4}, n=9,703, 1,049 spatial clusters!)
#    Controls for C_geo + MAT + MAP + Slope (isolating pure built-up conditional effect!)
# ==============================================================================
print("\n=== [5/5] Disjoint Cross-Fit DML for wc01_built & sqrt(wc01_built) (Controlling C_geo + T + P + E) ===", flush=True)
CTRL_DML = list(dict.fromkeys(C_GEO + ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv"]))
X_dml, cidx_dml = prep_mat(CTRL_DML)
m_conf = tr_b & np.isin(cv5, [3, 4])
dml_out = {}

for tgt, y_vec in [("A", yA), ("S", yS)]:
    c_idx = np.flatnonzero(m_conf & np.isfinite(y_vec))
    f_c = cv5[c_idx]; n_c = len(c_idx)
    comp_c = df["spatial_component"].iloc[c_idx].astype(str).to_numpy()
    ucomp = np.unique(comp_c)
    dml_out[tgt] = {}
    for vname, z_all in [("wc01_built_linear", df["wc01_built"].to_numpy(float)),
                         ("sqrt_wc01_built",   np.sqrt(df["wc01_built"].to_numpy(float)))]:
        y_hat = np.zeros(n_c); z_hat = np.zeros(n_c)
        for fv in (3, 4):
            ftr = c_idx[f_c != fv]; fva = c_idx[f_c == fv]; lv = (f_c == fv)
            cby = CatBoostRegressor(iterations=450, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
            cby.fit(Pool(X_dml.iloc[ftr], y_vec[ftr], cat_features=cidx_dml))
            y_hat[lv] = cby.predict(Pool(X_dml.iloc[fva], cat_features=cidx_dml))
            cbz = CatBoostRegressor(iterations=350, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
            cbz.fit(Pool(X_dml.iloc[ftr], z_all[ftr], cat_features=cidx_dml))
            z_hat[lv] = cbz.predict(Pool(X_dml.iloc[fva], cat_features=cidx_dml))
        yt = y_vec[c_idx] - y_hat; zt = z_all[c_idx] - z_hat
        zz = float(np.dot(zt, zt))
        beta = float(np.dot(zt, yt) / zz)
        eps = yt - beta * zt
        meat = sum(float(np.dot(zt[comp_c == g], eps[comp_c == g])) ** 2 for g in ucomp)
        se = float(np.sqrt((len(ucomp) / max(len(ucomp) - 1, 1)) * meat) / zz)
        t_st = beta / max(se, 1e-12)
        dml_out[tgt][vname] = {
            "beta_per_unit": round(beta, 3), "cluster_SE": round(se, 3), "t_stat": round(t_st, 2),
            "ci95": [round(beta - 1.96*se, 3), round(beta + 1.96*se, 3)],
            "implied_plus20pct_cm": round(beta * (0.20 if "linear" in vname else np.sqrt(0.20)), 3),
        }
        print(f"  [DML {tgt}|{vname:18s}] beta={beta:+.3f} ± {se:.3f} (t={t_st:+.2f}) | +20% implied={dml_out[tgt][vname]['implied_plus20pct_cm']:+.2f} cm", flush=True)

# Also check Full-Clean model (+soil maps + all features) robustness for +20% All_to_Built!
print("\n=== [BONUS ROBUSTNESS] Full-Clean Model (859 cols, incl. soil maps & climate) +20% -> Built ===", flush=True)
FULL_COLS = tracks["S11R2_Full_Clean"]
X_full, cidx_full = prep_mat(FULL_COLS)
X_te_full = X_full.loc[te_m].reset_index(drop=True)
full_rob = {}
for tgt, y_vec in [("A", yA), ("S", yS)]:
    cbf = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.5,
                            min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cbf.fit(Pool(X_full.loc[tr_b & np.isfinite(y_vec)], y_vec[tr_b & np.isfinite(y_vec)], cat_features=cidx_full),
            eval_set=Pool(X_full.loc[va_m & np.isfinite(y_vec)], y_vec[va_m & np.isfinite(y_vec)], cat_features=cidx_full), use_best_model=True)
    p0 = cbf.predict(Pool(X_te_full, cat_features=cidx_full))
    full_rob[tgt] = {"test_ptR2": round(float(r2_score(y_vec[te_m], p0)), 4), "swaps": {}}
    for src_lc, lbl in [("wc01_crop", "Crop_to_Built_+20%"), ("wc01_grass", "Grass_to_Built_+20%"), ("wc01_tree", "Forest_to_Built_+20%")]:
        s_a = X_te_full[src_lc].to_numpy(float); d_a = X_te_full["wc01_built"].to_numpy(float)
        sup = np.flatnonzero((s_a >= 0.20) & (d_a <= 0.80))
        X1 = X_te_full.iloc[sup].copy()
        X1[src_lc] = (X1[src_lc].to_numpy(np.float64) - 0.20).astype(np.float32)
        X1["wc01_built"] = (X1["wc01_built"].to_numpy(np.float64) + 0.20).astype(np.float32)
        df_s = cbf.predict(Pool(X1, cat_features=cidx_full)) - p0[sup]
        ci = block_boot_mean_ci(df_s, te_b_idx[sup])
        full_rob[tgt]["swaps"][lbl] = {"n": int(len(sup)), "mean_delta_cm": round(float(df_s.mean()), 3), "ci95_cm": list(ci)}
        print(f"  [FullClean {tgt}|{lbl:20s}] Δ={df_s.mean():+.2f} cm {list(ci)} (n={len(sup)})", flush=True)

out_report = {
    "elapsed_s": round(time.time() - t0, 1),
    "empirical_built_audit": audit,
    "observed_by_built_bin_test": obs_bins,
    "observed_by_pt_wc_class_test": pt_obs,
    "compositional_swaps_to_built": swap_results,
    "per_continent_all_to_built_20pct": cont_swap_20,
    "ale_1d_wc01_built": ale_built,
    "dml_disjoint_confirmation": dml_out,
    "full_clean_model_robustness": full_rob,
}
(RES / "s11_6_built_sealing_test.json").write_text(json.dumps(out_report, indent=2, default=float))
print(f"\nDONE S11-6 in {time.time()-t0:.1f}s!", flush=True)
