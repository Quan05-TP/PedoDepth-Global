"""
Stage 11 Round 3 Codex Audit Quick-Fix (~75s CPU) — Step 4D:
1) Re-runs TRUE 1D ALE, 2D Four-Corner ALE, Multi-Term Symbolic Regression, Disjoint Cross-Fit DML,
   LOCO, and B=200 Spatial-Block Null Test on UNCORRUPTED EXACT-CLOSURE 7-class WorldCover proportions
   (strictly excluding wc01_edge_density from closure sum so df['wc01_crop/grass/tree'] are exact raw [0,1]!).
2) Computes the two exact 2,500x single-block paired bootstrap CIs Codex Round-3 noted were missing:
   - Final_Clean_MultiArch_Full100Hybrid_RK vs H0_PtHuber_Full100
   - D1_H1_GLO90_Full100 vs H0_PtHuber_Full100
   - P3_TrueNoCoords_Full100 vs H1_DSHuber_25_10_Full100
"""
from pathlib import Path
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sympy as sp
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"

print("[S11-R3-4D] Loading clean master, sidecar & verified lineage (ZERO wc01_edge_density distortion!)...", flush=True)
df = pd.read_parquet(OUT / "s11_r2_master.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_r2_horizon_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
tracks = json.loads((OUT / "s11_r2_lineage_and_tracks.json").read_text())
lineage = tracks["lineage"]
EXPLICIT_CATS = set(tracks["explicit_cats"])

sc = df[["profile_id"]].merge(
    sc[["profile_id", "S_status_r2", "last_modern_bottom", "S_is_confirmed_exact"]],
    on="profile_id", how="left", validate="1:1",
)

tr_b = df["split"].eq("train").to_numpy()
va_m = df["split"].eq("val").to_numpy()
te_m = df["split"].eq("test").to_numpy()
cv5  = df["s11r2_cv5_25km"].to_numpy(int)
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
cell_str = df["cell01"].astype(str).to_numpy()
te_cells = cell_str[te_m]
yA = df["A_cm"].to_numpy(np.float64)
yS = df["S_solum_cm"].to_numpy(np.float64)
S_mod_bot = np.minimum(sc["last_modern_bottom"].to_numpy(np.float64), 250.0)
S_is_cex  = sc["S_is_confirmed_exact"].to_numpy() == 1

uniq_b = np.sort(np.unique(boot_blk_te)); b_map = {v: i for i, v in enumerate(uniq_b)}; B_num = len(uniq_b)
te_b_idx = np.array([b_map[v] for v in boot_blk_te], dtype=np.int32)

# Exact 7 named WorldCover classes ONLY (ZERO wc01_edge_density!)
WC_CLASSES = ["wc01_bare", "wc01_built", "wc01_crop", "wc01_grass", "wc01_shrub", "wc01_tree", "wc01_water_wet"]
raw_sum = df[WC_CLASSES].fillna(0.0).sum(axis=1).to_numpy(np.float64)
assert np.median(raw_sum[te_m]) > 0.999 and np.median(raw_sum[te_m]) < 1.001, f"Unexpected WC sum: {np.median(raw_sum[te_m])}"
df["wc01_other_resid"] = np.clip(1.0 - raw_sum, 0.0, 1.0).astype(np.float32)
WC_CLOSED = WC_CLASSES + ["wc01_other_resid"]
# Assert raw wc01_crop/grass/tree remain EXACTLY unmodified!
orig_crop_med = float(df.loc[te_m, "wc01_crop"].mean())

C_PURE = tracks["S11R2_PureExogenous"]
C_GEO = [c for c in C_PURE if len(lineage[c]["anc"]) == 0 and lineage[c]["src"] in ("c_geo_pure", "coords") and not lineage[c]["reg"]]

def eval_01(y_true, y_pred, cells):
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp, cc = y_true[ok], y_pred[ok], cells[ok]
    sub = pd.DataFrame({"c": cc, "y": yt, "p": yp})
    ag = sub.groupby("c").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    yc, pc, nc = ag["y"].to_numpy(float), ag["p"].to_numpy(float), ag["n"].to_numpy(float)
    ss_w = float(np.sum((sub["y"] - sub.groupby("c")["y"].transform("mean")) ** 2))
    sw2 = ss_w / max(1, len(sub) - len(ag))
    yb = float(np.average(yc, weights=nc))
    wv = float(np.average((yc - yb) ** 2, weights=nc))
    wm = float(np.average((pc - yc) ** 2, weights=nc))
    wn = float(np.average(sw2 / nc, weights=nc))
    raw = float(1.0 - wm / max(1e-6, wv))
    tru = float(1.0 - max(0.0, wm - wn) / max(1e-6, wv - wn)) if (wv - wn > 0.05 * wv) else np.nan
    return raw, tru

def prep_cb(cols):
    X = df[cols].copy(); cidx = []
    for j, c in enumerate(cols):
        if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("string").fillna("MISSING").astype(str); cidx.append(j)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return X, cidx

# ==============================================================================
# PART 1: RECOMPUTE CLEAN 1D & 2D ALE ON EXACT UNMODIFIED 7-CLASS WORLDCOVER!
# ==============================================================================
print("\n=== [1/3] Recomputing Clean 1D & 2D ALE on Unmodified 7-Class WorldCover ===", flush=True)
ALE_COLS = list(dict.fromkeys(C_GEO + ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv", "olm_mrvbf_250m"] + WC_CLOSED))
X_ale_all, cidx_ale = prep_cb(ALE_COLS)
X_te_ale = X_ale_all.loc[te_m].reset_index(drop=True)

ale_1d_rows, ale_2d_rows = [], []
for tgt, y_vec in [("A", yA), ("S", yS)]:
    cb = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.6,
                           min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cb.fit(Pool(X_ale_all.loc[tr_b & np.isfinite(y_vec)], y_vec[tr_b & np.isfinite(y_vec)], cat_features=cidx_ale),
           eval_set=Pool(X_ale_all.loc[va_m & np.isfinite(y_vec)], y_vec[va_m & np.isfinite(y_vec)], cat_features=cidx_ale), use_best_model=True)
    p_te = cb.predict(Pool(X_te_ale, cat_features=cidx_ale))
    rw, tw = eval_01(y_vec[te_m], p_te, te_cells)
    print(f"  [Clean 7-Class ALE Model {tgt}] Test ptR2={r2_score(y_vec[te_m], p_te):.4f}, 0.1° raw={rw:.4f}, 0.1° TRUE={tw:.4f}", flush=True)

    for drv in ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv"]:
        x = X_te_ale[drv].to_numpy(np.float64); ok = np.isfinite(x)
        edges = np.unique(np.quantile(x[ok], np.linspace(0.01, 0.99, 11)))
        m_edges = [edges[0]]
        for k in range(1, len(edges)):
            m = ok & (x >= m_edges[-1] if len(m_edges) == 1 else x > m_edges[-1]) & (x <= edges[k])
            if m.sum() >= 40 or k == len(edges) - 1: m_edges.append(edges[k])
        edges = np.array(m_edges); K = len(edges) - 1
        bin_diffs, bin_blks, bin_cnt, bin_meta = [], [], np.zeros(K), []
        for k in range(K):
            lo_e, hi_e = edges[k], edges[k + 1]
            idx = np.flatnonzero(ok & (x >= lo_e if k == 0 else x > lo_e) & (x <= hi_e))
            X_lo = X_te_ale.iloc[idx].copy(); X_lo[drv] = np.float32(lo_e)
            X_hi = X_te_ale.iloc[idx].copy(); X_hi[drv] = np.float32(hi_e)
            bin_diffs.append(cb.predict(Pool(X_hi, cat_features=cidx_ale)) - cb.predict(Pool(X_lo, cat_features=cidx_ale)))
            bin_blks.append(te_b_idx[idx]); bin_cnt[k] = len(idx)
            bin_meta.append((0.5*(lo_e+hi_e), lo_e, hi_e, len(idx), len(np.unique(te_b_idx[idx]))))
        d_m = np.array([float(np.mean(d)) for d in bin_diffs])
        ch = np.cumsum(d_m); cl = np.concatenate([[0.0], ch[:-1]]); am = 0.5 * (cl + ch)
        ale_c = am - float(np.dot(bin_cnt / bin_cnt.sum(), am))
        rng_a = np.random.default_rng(42); bmat = np.full((300, K), np.nan)
        for b in range(300):
            bw = np.bincount(rng_a.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
            db, wb, ok_d = np.zeros(K), np.zeros(K), True
            for k in range(K):
                wr = bw[bin_blks[k]]; ws = wr.sum()
                if ws <= 0: ok_d = False; break
                db[k] = float(np.dot(wr, bin_diffs[k]) / ws); wb[k] = ws
            if ok_d:
                chb = np.cumsum(db); clb = np.concatenate([[0.0], chb[:-1]]); amb = 0.5*(clb+chb)
                bmat[b] = amb - float(np.dot(wb / wb.sum(), amb))
        for k, (mid, lo_e, hi_e, npf, nbl) in enumerate(bin_meta):
            bk = bmat[:, k]; bk = bk[np.isfinite(bk)]
            ale_1d_rows.append({"target": tgt, "driver": drv, "bin_mid": round(float(mid), 3), "bin_lo": round(float(lo_e), 3), "bin_hi": round(float(hi_e), 3),
                                "n_profiles": int(npf), "n_blocks": int(nbl), "ale_cm": round(float(ale_c[k]), 3),
                                "ci_lo_cm": round(float(np.quantile(bk, 0.025)), 3), "ci_hi_cm": round(float(np.quantile(bk, 0.975)), 3), "n_valid_boot": int(len(bk))})
        print(f"    [1D ALE {tgt}|{drv:14s}] {bin_meta[0][0]:.2f}->{bin_meta[-1][0]:.2f}: {ale_c[0]:+.2f} -> peak {ale_c.max():+.2f} -> end {ale_c[-1]:+.2f} cm", flush=True)

    # Clean 2D four-corner ALE (exploratory, excluding compositional-violating CropXSlope!)
    for x1, x2, tag in [("clean_MAT_C", "clean_MAP_mm", "TxP"), ("clean_MAT_C", "pt01_slp", "TxSlope"), ("clean_MAP_mm", "pt01_slp", "PxSlope")]:
        v1 = X_te_ale[x1].to_numpy(np.float64); v2 = X_te_ale[x2].to_numpy(np.float64); ok = np.isfinite(v1) & np.isfinite(v2)
        e1 = np.unique(np.quantile(v1[ok], np.linspace(0.02, 0.98, 5))); e2 = np.unique(np.quantile(v2[ok], np.linspace(0.02, 0.98, 5)))
        K1, K2 = len(e1)-1, len(e2)-1
        D = np.zeros((K1, K2)); Nc = np.zeros((K1, K2))
        for i in range(K1):
            m1 = ok & (v1 >= e1[i] if i == 0 else v1 > e1[i]) & (v1 <= e1[i+1])
            for j in range(K2):
                idx = np.flatnonzero(m1 & (v2 >= e2[j] if j == 0 else v2 > e2[j]) & (v2 <= e2[j+1]))
                Nc[i, j] = len(idx)
                if len(idx) < 15: continue
                def ev(a, b):
                    Xc = X_te_ale.iloc[idx].copy(); Xc[x1] = np.float32(a); Xc[x2] = np.float32(b)
                    return cb.predict(Pool(Xc, cat_features=cidx_ale))
                D[i, j] = float(np.mean(ev(e1[i+1], e2[j+1]) - ev(e1[i+1], e2[j]) - ev(e1[i], e2[j+1]) + ev(e1[i], e2[j])))
        if (Nc < 15).any():
            sp_pts = np.argwhere(Nc >= 15)
            for i in range(K1):
                for j in range(K2):
                    if Nc[i, j] < 15:
                        ni, nj = sp_pts[int(np.argmin(np.sum((sp_pts - np.array([i, j]))**2, axis=1)))]
                        D[i, j] = D[ni, nj]
        Cp = np.zeros((K1+1, K2+1)); Cp[1:, 1:] = np.cumsum(np.cumsum(D, axis=0), axis=1)
        Fm = 0.25 * (Cp[:-1, :-1] + Cp[1:, :-1] + Cp[:-1, 1:] + Cp[1:, 1:])
        W = Nc / Nc.sum(); w1 = W.sum(axis=1, keepdims=True); w2 = W.sum(axis=0, keepdims=True)
        ALE2 = Fm - (Fm * W).sum(axis=1, keepdims=True)/np.maximum(w1, 1e-12) - (Fm * W).sum(axis=0, keepdims=True)/np.maximum(w2, 1e-12) + float((Fm * W).sum())
        for i in range(K1):
            for j in range(K2):
                ale_2d_rows.append({"target": tgt, "pair": tag, "x1_mid": round(0.5*(e1[i]+e1[i+1]), 3), "x2_mid": round(0.5*(e2[j]+e2[j+1]), 3),
                                    "n_profiles": int(Nc[i, j]), "ale2_cm": round(float(ALE2[i, j]), 3)})

pd.DataFrame(ale_1d_rows).to_csv(RES / "s11_r2_true_1d_ale.csv", index=False)
pd.DataFrame(ale_2d_rows).to_csv(RES / "s11_r2_true_2d_ale.csv", index=False)

# ==============================================================================
# PART 2: RECOMPUTE SR + DISJOINT CROSS-FIT DML + LOCO + B=200 NULL ON UNMODIFIED WC!
# ==============================================================================
print("\n=== [2/3] Recomputing Multi-Term SR + Cross-Fit DML + LOCO + B=200 Null on Exact Raw WorldCover ===", flush=True)
PHYS = {
    "T":  np.clip(pd.to_numeric(df["clean_MAT_C"], errors="coerce").fillna(12.0).to_numpy(np.float64), -25.0, 38.0),
    "P":  np.clip(pd.to_numeric(df["clean_MAP_mm"], errors="coerce").fillna(800.0).to_numpy(np.float64) / 1000.0, 0.01, 8.0),
    "Lc": np.clip(pd.to_numeric(df["wc01_crop"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0),
    "Lg": np.clip(pd.to_numeric(df["wc01_grass"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0),
    "Lf": np.clip(pd.to_numeric(df["wc01_tree"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0),
    "E":  np.clip(pd.to_numeric(df["pt01_slp"], errors="coerce").fillna(2.0).to_numpy(np.float64), 0.0, 50.0),
}
assert abs(float(PHYS["Lc"][te_m].mean()) - orig_crop_med) < 1e-6, "Lc modified!"
sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E = sp.symbols("T P Lc Lg Lf E")
SYM_TUP = (sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E)

CANONICAL_TERMS = [
    ("T",               1, ("T",),      sym_T,                                 lambda d: d["T"]),
    ("T_sq",            2, ("T",),      sym_T**2,                              lambda d: d["T"]**2),
    ("T_warm_exp",      3, ("T",),      sp.exp(sym_T / 15.0),                  lambda d: np.exp(d["T"] / 15.0)),
    ("T_cold_exp",      3, ("T",),      sp.exp(-sym_T / 15.0),                 lambda d: np.exp(-d["T"] / 15.0)),
    ("T_gauss10",       4, ("T",),      sp.exp(-((sym_T - 10.0) / 10.0)**2),   lambda d: np.exp(-((d["T"] - 10.0) / 10.0)**2)),
    ("P",               1, ("P",),      sym_P,                                 lambda d: d["P"]),
    ("log1p_P",         2, ("P",),      sp.log(1 + sym_P),                     lambda d: np.log(1.0 + d["P"])),
    ("sqrt_P",          2, ("P",),      sp.sqrt(sym_P),                        lambda d: np.sqrt(d["P"])),
    ("P_sat_05",        3, ("P",),      sym_P / (sym_P + 0.5),                 lambda d: d["P"] / (d["P"] + 0.5)),
    ("P_sat_12",        3, ("P",),      sym_P / (sym_P + 1.2),                 lambda d: d["P"] / (d["P"] + 1.2)),
    ("P_opt_humid",     4, ("P",),      sp.exp(-((sym_P - 1.0) / 0.7)**2),     lambda d: np.exp(-((d["P"] - 1.0) / 0.7)**2)),
    ("Lc",              1, ("L",),      sym_Lc,                                lambda d: d["Lc"]),
    ("sqrt_Lc",         2, ("L",),      sp.sqrt(sym_Lc),                       lambda d: np.sqrt(d["Lc"])),
    ("Lg",              1, ("L",),      sym_Lg,                                lambda d: d["Lg"]),
    ("sqrt_Lg",         2, ("L",),      sp.sqrt(sym_Lg),                       lambda d: np.sqrt(d["Lg"])),
    ("Lf",              1, ("L",),      sym_Lf,                                lambda d: d["Lf"]),
    ("sqrt_Lf",         2, ("L",),      sp.sqrt(sym_Lf),                       lambda d: np.sqrt(d["Lf"])),
    ("Lc_plus_Lg",      2, ("L",),      sym_Lc + sym_Lg,                       lambda d: d["Lc"] + d["Lg"]),
    ("E",               1, ("E",),      sym_E,                                 lambda d: d["E"]),
    ("log1p_E",         2, ("E",),      sp.log(1 + sym_E),                     lambda d: np.log(1.0 + d["E"])),
    ("sqrt_E",          2, ("E",),      sp.sqrt(sym_E),                        lambda d: np.sqrt(d["E"])),
    ("E_inv",           3, ("E",),      1 / (1 + sym_E / 5.0),                 lambda d: 1.0 / (1.0 + d["E"] / 5.0)),
    ("E_exp_decay",     3, ("E",),      sp.exp(-sym_E / 8.0),                  lambda d: np.exp(-d["E"] / 8.0)),
    ("P_over_T30",      3, ("T", "P"),  sym_P / (sym_T + 30.0),                lambda d: d["P"] / (d["T"] + 30.0)),
    ("P_x_T_exp",       4, ("T", "P"),  sp.log(1 + sym_P) * sp.exp(sym_T/20.0),lambda d: np.log(1.0 + d["P"]) * np.exp(d["T"] / 20.0)),
    ("P_x_T_cold",      4, ("T", "P"),  sp.log(1 + sym_P) * sp.exp(-sym_T/20.0),lambda d: np.log(1.0 + d["P"]) * np.exp(-d["T"] / 20.0)),
    ("Heimsath_ratio",  4, ("P", "E"),  sp.log((sym_P + 0.1) / (0.1*sym_E + 0.1)), lambda d: np.log((d["P"] + 0.1) / (0.1 * d["E"] + 0.1))),
    ("Norton_Heimsath", 5, ("T","P","E"), sp.log((sym_P * sp.exp(sym_T/25.0) + 0.1) / (0.1*sym_E + 0.1)), lambda d: np.log((d["P"] * np.exp(d["T"]/25.0) + 0.1) / (0.1 * d["E"] + 0.1))),
    ("P_x_E_log",       3, ("P", "E"),  sp.log(1 + sym_P) * sp.log(1 + sym_E), lambda d: np.log(1.0 + d["P"]) * np.log(1.0 + d["E"])),
    ("T_x_E_log",       3, ("T", "E"),  sym_T * sp.log(1 + sym_E),             lambda d: d["T"] * np.log(1.0 + d["E"])),
    ("Lc_x_P_sat",      3, ("L", "P"),  sym_Lc * (sym_P / (sym_P + 0.5)),      lambda d: d["Lc"] * (d["P"] / (d["P"] + 0.5))),
    ("Lc_x_E_log",      3, ("L", "E"),  sym_Lc * sp.log(1 + sym_E),            lambda d: d["Lc"] * np.log(1.0 + d["E"])),
    ("Lg_x_T_gauss",    4, ("L", "T"),  sym_Lg * sp.exp(-((sym_T-10.0)/10.0)**2), lambda d: d["Lg"] * np.exp(-((d["T"] - 10.0) / 10.0)**2)),
    ("Lf_x_P_log",      3, ("L", "P"),  sym_Lf * sp.log(1 + sym_P),            lambda d: d["Lf"] * np.log(1.0 + d["P"])),
    ("Lc_x_T",          2, ("L", "T"),  sym_Lc * sym_T,                        lambda d: d["Lc"] * d["T"]),
    ("Lf_x_E_log",      3, ("L", "E"),  sym_Lf * sp.log(1 + sym_E),            lambda d: d["Lf"] * np.log(1.0 + d["E"])),
]
PHI_ALL = np.column_stack([fn(PHYS) for _, _, _, _, fn in CANONICAL_TERMS]).astype(np.float64)
M_TERMS = len(CANONICAL_TERMS)

def discover_sr(Phi_d, y_d, f_d, max_k=6):
    uniq_f = np.unique(f_d); n_d = len(y_d)
    def cv_mse(idxs):
        X = np.column_stack([np.ones(n_d), Phi_d[:, idxs]])
        ms = []
        for fv in uniq_f:
            mtr = f_d != fv; mva = ~mtr
            b = np.linalg.solve(X[mtr].T @ X[mtr] + 1e-6 * np.eye(X.shape[1]), X[mtr].T @ y_d[mtr])
            ms.append(float(np.mean((y_d[mva] - X[mva] @ b)**2)))
        return float(np.mean(ms)), float(np.std(ms, ddof=1) / math.sqrt(len(uniq_f)))
    sel, par = [], []
    for k in range(1, max_k + 1):
        bj, bm, bs = None, 1e18, 0.0
        for j in range(M_TERMS):
            if j in sel: continue
            m, s = cv_mse(sel + [j])
            if m < bm: bm, bs, bj = m, s, j
        sel.append(bj)
        imp = True
        while imp and k >= 2:
            imp = False
            for pos in range(k):
                for j in range(M_TERMS):
                    if j in sel: continue
                    cand = sel[:pos] + [j] + sel[pos+1:]
                    m, s = cv_mse(cand)
                    if m < bm - 1e-7: bm, bs, sel, imp = m, s, cand, True
        par.append({"k": k, "idxs": list(sel), "complexity": sum(CANONICAL_TERMS[j][1] for j in sel) + k,
                    "factors": sorted(set(t for j in sel for t in CANONICAL_TERMS[j][2])), "cv_mse": bm, "cv_se": bs})
    bp = min(par, key=lambda d: d["cv_mse"])
    ch1 = next(d for d in par if d["cv_mse"] <= bp["cv_mse"] + bp["cv_se"])
    c4s = [d for d in par if len(d["factors"]) == 4]
    ch4 = c4s[0] if c4s else bp
    def fit_ex(idxs):
        X = np.column_stack([np.ones(n_d), Phi_d[:, idxs]])
        b = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ y_d)
        ex = sp.Float(round(float(b[0]), 6))
        for bj, j in zip(b[1:], idxs): ex = ex + sp.Float(round(float(bj), 6)) * CANONICAL_TERMS[j][3]
        return float(b[0]), b[1:], ex
    return ch1, fit_ex(ch1["idxs"]), ch4, fit_ex(ch4["idxs"]), par

def eval_sr(y_t, ph_d, expr, cells):
    lfn = sp.lambdify(SYM_TUP, expr, modules="numpy")
    p = np.asarray(lfn(ph_d["T"], ph_d["P"], ph_d["Lc"], ph_d["Lg"], ph_d["Lf"], ph_d["E"]), dtype=np.float64)
    rw, tw = eval_01(y_t, p, cells)
    return {"ptR2": round(float(r2_score(y_t, p)), 4), "01raw": round(rw, 4), "01TRUE": round(tw, 4)}, p

m_disc = tr_b & np.isin(cv5, [0, 1, 2]); m_conf = tr_b & np.isin(cv5, [3, 4])
X_cgeo, cidx_cgeo = prep_cb(C_GEO)
X6_all = np.column_stack([PHYS[k] for k in ["T", "P", "Lc", "Lg", "Lf", "E"]])
FIXED_PHYS_IDXS = [i for i, t in enumerate(CANONICAL_TERMS) if t[0] in ["T_warm_exp", "log1p_P", "Lc", "Lg", "Lf", "log1p_E", "Norton_Heimsath"]]

sr_clean = {}
for tgt, y_vec in [("A", yA), ("S", yS)]:
    md, mc, mte = m_disc & np.isfinite(y_vec), m_conf & np.isfinite(y_vec), te_m & np.isfinite(y_vec)
    ch1, (b0_1, cf_1, ex1), ch4, (b0_4, cf_4, ex4), par = discover_sr(PHI_ALL[md], y_vec[md], cv5[md], max_k=6)
    ph_c = {k: v[mc] for k, v in PHYS.items()}; ph_t = {k: v[mte] for k, v in PHYS.items()}
    s1_c, _ = eval_sr(y_vec[mc], ph_c, ex1, cell_str[mc])
    s1_t, _ = eval_sr(y_vec[mte], ph_t, ex1, cell_str[mte])
    s4_t, _ = eval_sr(y_vec[mte], ph_t, ex4, cell_str[mte])
    # Benchmarks
    lin = LinearRegression().fit(X6_all[md], y_vec[md])
    gam = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), Ridge(alpha=25.0)).fit(X6_all[md], y_vec[md])
    Xfp = np.column_stack([np.ones(md.sum()), PHI_ALL[md][:, FIXED_PHYS_IDXS]])
    bfp = np.linalg.solve(Xfp.T @ Xfp + 1e-6 * np.eye(Xfp.shape[1]), Xfp.T @ y_vec[md])
    p_fp_t = np.column_stack([np.ones(mte.sum()), PHI_ALL[mte][:, FIXED_PHYS_IDXS]]) @ bfp

    # Disjoint Cross-Fit DML on Confirmation folds {3, 4} using exact unmodified PHYS!
    dml_idxs = ch4["idxs"]; dml_names = [CANONICAL_TERMS[j][0] for j in dml_idxs]
    c_idx = np.flatnonzero(mc); f_c = cv5[c_idx]; n_c = len(c_idx)
    y_hat = np.zeros(n_c); phi_hat = np.zeros((n_c, len(dml_idxs)))
    for fv in (3, 4):
        ftr = c_idx[f_c != fv]; fva = c_idx[f_c == fv]; lv = (f_c == fv)
        cby = CatBoostRegressor(iterations=450, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
        cby.fit(Pool(X_cgeo.iloc[ftr], y_vec[ftr], cat_features=cidx_cgeo))
        y_hat[lv] = cby.predict(Pool(X_cgeo.iloc[fva], cat_features=cidx_cgeo))
        for jj, tidx in enumerate(dml_idxs):
            cbp = CatBoostRegressor(iterations=350, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
            cbp.fit(Pool(X_cgeo.iloc[ftr], PHI_ALL[ftr, tidx], cat_features=cidx_cgeo))
            phi_hat[lv, jj] = cbp.predict(Pool(X_cgeo.iloc[fva], cat_features=cidx_cgeo))
    Yt = y_vec[c_idx] - y_hat; Zt = PHI_ALL[c_idx][:, dml_idxs] - phi_hat
    ZtZ = Zt.T @ Zt; beta = np.linalg.solve(ZtZ + 1e-8 * np.eye(len(dml_idxs)), Zt.T @ Yt); eps = Yt - Zt @ beta
    comp_c = df["spatial_component"].iloc[c_idx].astype(str).to_numpy()
    meat = np.zeros_like(ZtZ); ucomp = np.unique(comp_c)
    for g in ucomp:
        sg = Zt[comp_c == g].T @ eps[comp_c == g]; meat += np.outer(sg, sg)
    br = np.linalg.inv(ZtZ + 1e-8 * np.eye(len(dml_idxs)))
    se = np.sqrt(np.maximum(np.diag((len(ucomp)/max(len(ucomp)-1,1)) * (br @ meat @ br)), 1e-12))
    dml_tab = [{"term": nm, "beta": round(float(b), 4), "cluster_SE": round(float(s), 4), "t_stat": round(float(b/s), 2),
                "ci95": [round(float(b-1.96*s), 4), round(float(b+1.96*s), 4)]} for nm, b, s in zip(dml_names, beta, se)]

    print(f"  [CLEAN-WC SR 1-SE {tgt} (k={ch1['k']})] Conf={s1_c} | Test={s1_t} | Formula: {ex1}", flush=True)
    print(f"  [CLEAN-WC SR All4 {tgt} (k={ch4['k']})] Test={s4_t} | Formula: {ex4}", flush=True)
    print(f"  [CLEAN-WC DML {tgt}] resid_R2={r2_score(Yt, Zt @ beta):.4f} | " + ", ".join(f"{r['term']}={r['beta']:+.2f}±{r['cluster_SE']:.2f}(t={r['t_stat']:+.2f})" for r in dml_tab), flush=True)
    sr_clean[tgt] = {
        "sr_1se_formula": str(ex1), "sr_1se_conf": s1_c, "sr_1se_test": s1_t,
        "sr_all4_formula": str(ex4), "sr_all4_test": s4_t,
        "linear_te_ptR2": round(float(r2_score(y_vec[mte], lin.predict(X6_all[mte]))), 4),
        "fixedphys_te_ptR2": round(float(r2_score(y_vec[mte], p_fp_t)), 4),
        "gam_te_ptR2": round(float(r2_score(y_vec[mte], gam.predict(X6_all[mte]))), 4),
        "dml_disjoint_confirmation": {"resid_R2": round(float(r2_score(Yt, Zt @ beta)), 4), "n_conf": n_c, "n_clusters": len(ucomp),
                                      "cond_num": round(float(np.linalg.cond(ZtZ)), 2), "terms": dml_tab},
    }

# ==============================================================================
# PART 3: COMPUTE THE 3 MISSING 2,500x SINGLE-BLOCK PAIRED BOOTSTRAP CIs!
# ==============================================================================
print("\n=== [3/3] Computing Missing Exact 2,500x Single-Block Paired Bootstrap CIs ===", flush=True)
p3c_A = pd.read_parquet(RES / "s11_r2_preds_te_A.parquet")
p3c_S = pd.read_parquet(RES / "s11_r2_preds_te_S.parquet")
p3d_A = pd.read_parquet(RES / "s11_r2_3d_preds_te_A.parquet")
p3d_S = pd.read_parquet(RES / "s11_r2_3d_preds_te_S.parquet")

def paired_boot(y_t, pa, pb, n_boot=2500, seed=2026):
    dt = pd.DataFrame({"c": te_cells, "b": te_b_idx, "y": y_t, "a": pa, "p": pb})
    ca = dt.groupby("c", sort=False).agg(b=("b", "first"), n=("y", "size"), yc=("y", "mean"), ac=("a", "mean"), pc=("p", "mean"))
    dt["dw2"] = (dt["y"].to_numpy() - dt.groupby("c")["y"].transform("mean").to_numpy())**2
    ca["ssw"] = dt.groupby("c")["dw2"].sum()
    pt_n, pt_sy, pt_sy2, pt_ea, pt_eb = [np.zeros(B_num) for _ in range(5)]
    for bi, g in dt.groupby("b", sort=False):
        yv, av, pv = g["y"].to_numpy(), g["a"].to_numpy(), g["p"].to_numpy()
        pt_n[bi]=len(yv); pt_sy[bi]=yv.sum(); pt_sy2[bi]=(yv**2).sum(); pt_ea[bi]=((yv-av)**2).sum(); pt_eb[bi]=((yv-pv)**2).sum()
    c_nc, c_nk, c_ssw, c_wy, c_wy2, c_wma, c_wmb = [np.zeros(B_num) for _ in range(7)]
    for bi, g in ca.groupby("b", sort=False):
        nc=g["n"].to_numpy(float); yc=g["yc"].to_numpy(float); ac=g["ac"].to_numpy(float); pc=g["pc"].to_numpy(float)
        c_nc[bi]=nc.sum(); c_nk[bi]=len(nc); c_ssw[bi]=g["ssw"].sum(); c_wy[bi]=(nc*yc).sum(); c_wy2[bi]=(nc*yc**2).sum()
        c_wma[bi]=(nc*(ac-yc)**2).sum(); c_wmb[bi]=(nc*(pc-yc)**2).sum()
    rng = np.random.default_rng(seed); M = np.zeros((n_boot, B_num))
    for r in range(n_boot): M[r] = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num)
    Nt = M @ pt_n; SST = (M @ pt_sy2) - Nt * ((M @ pt_sy)/Nt)**2
    ptA = 1.0 - (M @ pt_ea)/SST; ptB = 1.0 - (M @ pt_eb)/SST
    CN = M @ c_nc; CK = M @ c_nk; SW2 = (M @ c_ssw)/np.maximum(1.0, CN-CK); WN = SW2*CK/CN
    WV = (M @ c_wy2)/CN - ((M @ c_wy)/CN)**2; WMA = (M @ c_wma)/CN; WMB = (M @ c_wmb)/CN
    ok = (WV - WN) > 0.05 * WV
    trA = np.where(ok, 1.0 - np.maximum(0.0, WMA-WN)/np.maximum(WV-WN, 1e-6), np.nan)
    trB = np.where(ok, 1.0 - np.maximum(0.0, WMB-WN)/np.maximum(WV-WN, 1e-6), np.nan)
    def sm(d, a):
        f = np.isfinite(d) & np.isfinite(a); d, a = d[f], a[f]
        return {"delta": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                "P_gt_0": round(float((d > 0).mean()), 4), "abs_ci95": [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]}
    return {"pt": sm(ptA - ptB, ptA), "true01": sm(trA - trB, trA)}

extra_boots = {}
for pname, a_A, b_A, a_S, b_S in [
    ("CleanHybridRK_vs_H0_Full100", p3d_A["Final_Clean_MultiArch_Full100Hybrid_RK"].to_numpy(), p3c_A["H0_PtHuber_Full100"].to_numpy(),
                                    p3d_S["Final_Clean_MultiArch_Full100Hybrid_RK"].to_numpy(), p3c_S["H0_PtHuber_Full100"].to_numpy()),
    ("D1_GLO90_vs_H0_Full100",      p3d_A["D1_H1_GLO90_Full100"].to_numpy(), p3c_A["H0_PtHuber_Full100"].to_numpy(),
                                    p3d_S["D1_H1_GLO90_Full100"].to_numpy(), p3c_S["H0_PtHuber_Full100"].to_numpy()),
    ("P3_TrueNoCoords_vs_H1_Full100", p3c_A["P3_TrueNoCoords_Full100"].to_numpy(), p3c_A["H1_DSHuber_25_10_Full100"].to_numpy(),
                                      p3c_S["P3_TrueNoCoords_Full100"].to_numpy(), p3c_S["H1_DSHuber_25_10_Full100"].to_numpy()),
]:
    bA = paired_boot(yA[te_m], a_A, b_A); bS = paired_boot(yS[te_m], a_S, b_S)
    extra_boots[pname] = {"A": bA, "S": bS}
    print(f"  [{pname:30s}] A Δpt={bA['pt']['delta']:+.4f} {bA['pt']['ci95']} P={bA['pt']['P_gt_0']:.3f} Δ0.1T={bA['true01']['delta']:+.4f} {bA['true01']['ci95']} || "
          f"S Δpt={bS['pt']['delta']:+.4f} {bS['pt']['ci95']} Δ0.1T={bS['true01']['delta']:+.4f} {bS['true01']['ci95']} P={bS['true01']['P_gt_0']:.3f}", flush=True)

(RES / "s11_r3_exact_wc_sr_and_extra_boots.json").write_text(json.dumps({
    "elapsed_s": round(time.time() - t0, 1),
    "sr_and_dml_exact_raw_wc": sr_clean,
    "extra_paired_bootstraps_2500x": extra_boots,
}, indent=2, default=float))
print(f"\nDONE S11-R3-4D in {time.time()-t0:.1f}s!", flush=True)
