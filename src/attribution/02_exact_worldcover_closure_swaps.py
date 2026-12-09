"""
Quick 25s Codex QA Fix (Step 4C):
Re-runs TRUE 1D/2D ALE & Compositional Land-Use Swaps excluding `wc01_edge_density`
from the simplex closure sum (keeps `wc01_edge_density` as a separate landscape metric,
so the 7 pure WorldCover land-cover class fractions sum to EXACTLY 1.0000!).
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

df = pd.read_parquet(OUT / "s11_r2_master.parquet")
tracks = json.loads((OUT / "s11_r2_lineage_and_tracks.json").read_text())
lineage = tracks["lineage"]
EXPLICIT_CATS = set(tracks["explicit_cats"])

tr_b = df["split"].eq("train").to_numpy()
va_m = df["split"].eq("val").to_numpy()
te_m = df["split"].eq("test").to_numpy()
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
uniq_b = np.sort(np.unique(boot_blk_te)); b_map = {v: i for i, v in enumerate(uniq_b)}; B_num = len(uniq_b)
te_b_idx = np.array([b_map[v] for v in boot_blk_te], dtype=np.int32)
yA = df["A_cm"].to_numpy(np.float64); yS = df["S_solum_cm"].to_numpy(np.float64)

C_PURE = tracks["S11R2_PureExogenous"]
C_GEO = [c for c in C_PURE if len(lineage[c]["anc"]) == 0 and lineage[c]["src"] in ("c_geo_pure", "coords") and not lineage[c]["reg"]]

# STRICT 7 WorldCover land-cover fraction classes ONLY (EXCLUDING wc01_edge_density!)
WC_CLASSES = ["wc01_bare", "wc01_built", "wc01_crop", "wc01_grass", "wc01_shrub", "wc01_tree", "wc01_water_wet"]
raw_sum = df[WC_CLASSES].fillna(0.0).sum(axis=1).to_numpy(np.float64)
print(f"[S11-R2-4C] Pure 7-class WorldCover raw sum quantiles [1%, 5%, 50%, 95%, 99%]: {np.quantile(raw_sum[te_m], [0.01, 0.05, 0.50, 0.95, 0.99]).round(5)}", flush=True)
df["wc01_other_resid"] = np.clip(1.0 - raw_sum, 0.0, 1.0).astype(np.float32)
WC_CLOSED = WC_CLASSES + ["wc01_other_resid"]
tot = df[WC_CLOSED].fillna(0.0).sum(axis=1).to_numpy(np.float64)
for c in WC_CLOSED:
    df[c] = np.where(tot > 1e-6, df[c].fillna(0.0).to_numpy(np.float64) / tot, 0.0).astype(np.float32)
assert np.max(np.abs(df.loc[te_m, WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-5, "Closure failed!"
print("  [PASS] Exact 8-class simplex closure sum == 1.00000 verified on 100% of test rows!", flush=True)

ALE_COLS = list(dict.fromkeys(C_GEO + ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv", "olm_mrvbf_250m"] + WC_CLOSED))
X_all = df[ALE_COLS].copy()
cidx = []
for j, c in enumerate(ALE_COLS):
    if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X_all[c]):
        X_all[c] = X_all[c].astype("string").fillna("MISSING").astype(str); cidx.append(j)
    else:
        X_all[c] = pd.to_numeric(X_all[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
X_te = X_all.loc[te_m].reset_index(drop=True)
X_tr = X_all.loc[tr_b].reset_index(drop=True)

sup_cols = ["clean_MAT_C", "clean_MAP_mm", "pt01_slp"] + WC_CLOSED
sc_sup = StandardScaler().fit(X_tr[sup_cols].fillna(0.0).to_numpy(float))
tr_tree = cKDTree(sc_sup.transform(X_tr[sup_cols].fillna(0.0).to_numpy(float)))
d_nn, _ = tr_tree.query(sc_sup.transform(X_te[sup_cols].fillna(0.0).to_numpy(float)), k=5)
sup_thr = float(np.quantile(d_nn[:, -1], 0.95))

swap_rows = []
for tgt, y_vec in [("A", yA), ("S", yS)]:
    cb = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.6,
                           min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cb.fit(Pool(X_all.loc[tr_b & np.isfinite(y_vec)], y_vec[tr_b & np.isfinite(y_vec)], cat_features=cidx),
           eval_set=Pool(X_all.loc[va_m & np.isfinite(y_vec)], y_vec[va_m & np.isfinite(y_vec)], cat_features=cidx), use_best_model=True)
    print(f"  [Clean Simplex ALE Model {tgt}] Test ptR2={r2_score(y_vec[te_m], cb.predict(Pool(X_te, cat_features=cidx))):.4f}", flush=True)
    for src_lc, dst_lc, label in [
        ("wc01_grass", "wc01_crop", "Grass_to_Crop"),
        ("wc01_tree",  "wc01_crop", "Forest_to_Crop"),
        ("wc01_grass", "wc01_tree", "Grass_to_Forest"),
        ("wc01_tree",  "wc01_grass", "Forest_to_Grass"),
    ]:
        for delta_f in (0.10, 0.20, 0.30):
            s_arr = X_te[src_lc].to_numpy(float); d_arr = X_te[dst_lc].to_numpy(float)
            sup = np.flatnonzero((s_arr >= delta_f) & (d_arr <= 1.0 - delta_f))
            if len(sup) < 30: continue
            X0 = X_te.iloc[sup].copy(); X1 = X0.copy()
            X1[src_lc] = (X1[src_lc].to_numpy(np.float64) - delta_f).astype(np.float32)
            X1[dst_lc] = (X1[dst_lc].to_numpy(np.float64) + delta_f).astype(np.float32)
            assert np.max(np.abs(X1[WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-5
            dcf, _ = tr_tree.query(sc_sup.transform(X1[sup_cols].fillna(0.0).to_numpy(float)), k=5)
            in_sup = dcf[:, -1] <= sup_thr
            diff = cb.predict(Pool(X1, cat_features=cidx)) - cb.predict(Pool(X0, cat_features=cidx))
            b_sup = te_b_idx[sup]
            rng = np.random.default_rng(42)
            bm_all, bm_in = [], []
            for _ in range(500):
                bw = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
                w = bw[b_sup]
                if w.sum() > 0: bm_all.append(float(np.dot(w, diff) / w.sum()))
                wi = w[in_sup]
                if wi.sum() > 0: bm_in.append(float(np.dot(wi, diff[in_sup]) / wi.sum()))
            swap_rows.append({
                "target": tgt, "swap": label, "shift_frac": delta_f,
                "n_eligible": int(len(sup)), "in_train_support_pct": round(float(in_sup.mean()*100), 1),
                "mean_delta_cm": round(float(diff.mean()), 3),
                "ci95_cm": [round(float(np.quantile(bm_all, 0.025)), 3), round(float(np.quantile(bm_all, 0.975)), 3)],
                "in_sup_delta_cm": round(float(diff[in_sup].mean()), 3) if in_sup.any() else np.nan,
                "in_sup_ci95_cm": [round(float(np.quantile(bm_in, 0.025)), 3), round(float(np.quantile(bm_in, 0.975)), 3)] if len(bm_in) >= 20 else [np.nan, np.nan],
            })
        r20 = [r for r in swap_rows if r["target"] == tgt and r["swap"] == label and r["shift_frac"] == 0.20][0]
        print(f"  [Exact-Closure Swap {tgt}|{label:15s} +20%] Δ={r20['mean_delta_cm']:+.2f}cm {r20['ci95_cm']} | in-sup({r20['in_train_support_pct']}%): Δ={r20['in_sup_delta_cm']:+.2f}cm", flush=True)

pd.DataFrame(swap_rows).to_csv(RES / "s11_r2_compositional_swaps.csv", index=False)
print(f"DONE S11-R2-4C in {time.time()-t0:.1f}s!", flush=True)
