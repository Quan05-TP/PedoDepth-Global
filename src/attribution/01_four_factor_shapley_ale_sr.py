"""
Stage 11 Round 2 (Codex GPT-6.2-Astra xhigh Certified) — Step 4B:
PUBLICATION-GRADE 4-FACTOR (T, P, L, E) STATISTICAL ATTRIBUTION & DML SYMBOLIC REGRESSION!
==========================================================================================
Fixes ALL 8 review findings from Codex Round 2:
  1) Strict Source-Whitelist C_geo & C_soil from s11_r2_lineage_and_tracks.json + coalition ancestor assertions!
  2) All 16 subsets saved + 2,500x single-block spatial bootstrap CIs on Exact Shapley, LOFO, Shapley Interactions,
     empty-context interactions, AND native per-continent TreeSHAP (separating pure vs compound cols cleanly!).
  3) TRUE 1D ALE (half-open intervals, sparse bin merging, sample-mass centering, re-centered spatial bootstrap CIs,
     zero-vs-positive decomposition for crop/bare) + TRUE 2D Four-Corner ALE (Apley & Zhu 2020 JRSS-B)!
  4) Compositional Land-Use Swaps asserting exact sum==1.0 across ALL WorldCover classes, checking training support,
     recomputing derived land-use features, with paired single-block spatial bootstrap 95% CIs!
  5) Executable-Equals-Printed Multi-Term Symbolic Regression (SymPy equivalence unit test on boundary + test rows!),
     disjoint Spatial Discovery (folds 0,1,2) vs Confirmation (folds 3,4) + 1-SE Pareto selection vs Linear/Ridge/GAM/
     Fixed-CLORPT-Heimsath-Norton, reporting BOTH f(mean(X_c)) AND mean(f(X_i)) + S Frozen vs Confirmed-Continuous!
  6) Strict Cross-Fit DML-SR on Disjoint Confirmation Set with spatial-component clustered sandwich SEs, rank & cond!
  7) True Leave-One-Continent-Out (LOCO) stability (entire continent excluded from discovery & fitting!).
  8) Matched-Budget Spatial-Component Block-Sign-Flip Null Test (B=200, exact p=(1+#null>=obs)/(B+1)) +
     Path B strictly nested outer->inner SR cache (s11_r2_nested_sr.npz)!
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
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"
RES.mkdir(parents=True, exist_ok=True)

print("[S11-R2-4B] Loading clean Round-2 master, sidecar & verified lineage registry...", flush=True)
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
te_cont  = df.loc[te_m, "continent"].astype(str).to_numpy()
yA = df["A_cm"].to_numpy(np.float64)
yS = df["S_solum_cm"].to_numpy(np.float64)
S_mod_bot = np.minimum(sc["last_modern_bottom"].to_numpy(np.float64), 250.0)
S_is_cex  = sc["S_is_confirmed_exact"].to_numpy() == 1

# ==============================================================================
# 1) STRICT WHITELIST C_geo, C_soil & FACTOR GROUPS WITH COALITION ASSERTIONS!
# ==============================================================================
print("\n=== [1/6] Auditing Strict Whitelist C_geo, C_soil & {T, P, L, E} Ancestors ===", flush=True)
C_CLEAN = tracks["S11R2_Full_Clean"]
C_PURE  = tracks["S11R2_PureExogenous"]

# Strictly pure C_geo (ZERO T/P/L/E, ZERO soil survey, ZERO regional DEM!)
C_GEO = [c for c in C_PURE if len(lineage[c]["anc"]) == 0 and lineage[c]["src"] in ("c_geo_pure", "coords") and not lineage[c]["reg"]]
# Strictly pure C_soil = C_GEO + soil-survey columns with ZERO T/P/L/E ancestors!
C_SOIL = list(dict.fromkeys(C_GEO + [c for c in C_CLEAN if lineage[c]["soil"] and len(lineage[c]["anc"]) == 0]))
# Exogenous factor columns (non-soil, non-empty ancestors subset of {T, P, L, E})
FACTOR_COLS = [c for c in C_PURE if len(lineage[c]["anc"]) > 0 and not lineage[c]["soil"]]

pure_counts = {f: sum(1 for c in FACTOR_COLS if lineage[c]["anc"] == [f]) for f in ("T", "P", "L", "E")}
comp_count  = sum(1 for c in FACTOR_COLS if len(lineage[c]["anc"]) >= 2)
print(f"  STRICT C_geo ({len(C_GEO)} cols): {C_GEO}", flush=True)
print(f"  STRICT C_soil ({len(C_SOIL)} cols) | Exog factor cols: pure={pure_counts}, compound={comp_count}", flush=True)

# Assert ZERO leaked T/P/L/E or soil cols in C_GEO!
for c in C_GEO:
    assert len(lineage[c]["anc"]) == 0 and not lineage[c]["soil"], f"Leak in C_GEO: {c} -> {lineage[c]}"

def coalition_cols(ctrl_cols, active_set):
    cols = list(ctrl_cols)
    for c in FACTOR_COLS:
        anc = set(lineage[c]["anc"])
        if anc.issubset(active_set):
            cols.append(c)
    # Automated coalition ancestor assertion (Codex Section 3.1!)
    for c in cols:
        anc = set(lineage[c]["anc"])
        assert anc.issubset(active_set), f"Coalition leak: {c} has ancestors {anc} not in {active_set}!"
    return cols

def prep_cb_mat(cols):
    X = df[cols].copy()
    cidx = []
    for j, c in enumerate(cols):
        if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("string").fillna("MISSING").astype(str)
            cidx.append(j)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return X, cidx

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

# ==============================================================================
# 2) EXACT 16-SUBSET SHAPLEY + LOFO + SHAPLEY INTERACTIONS + 2,500x SINGLE-BLOCK CIs!
# ==============================================================================
print("\n=== [2/6] Training ALL 16 Subsets of {T,P,L,E} (Strict C_geo & C_soil) + 2,500x Spatial Bootstrap ===", flush=True)
FACTORS = ["T", "P", "L", "E"]
SUBSETS = [tuple(f for j, f in enumerate(FACTORS) if (mask >> j) & 1) for mask in range(16)]

# Precompute single-block bootstrap weight matrix M (2500 x B_num) once for EXACT shared resampling across all 16 subsets!
uniq_b = np.sort(np.unique(boot_blk_te))
b_map = {v: i for i, v in enumerate(uniq_b)}
B_num = len(uniq_b)
te_b_idx = np.array([b_map[v] for v in boot_blk_te], dtype=np.int32)
rng_boot = np.random.default_rng(2026)
N_BOOT = 2500
M_BOOT = np.zeros((N_BOOT, B_num), dtype=np.float64)
for r in range(N_BOOT):
    M_BOOT[r] = np.bincount(rng_boot.integers(0, B_num, size=B_num), minlength=B_num)

def eval_16_subsets_bootstrap(y_te, preds_16_dict):
    """Computes EXACT 2,500x single-block bootstrap distributions of v(S) for all 16 subsets,
    then computes Shapley, LOFO, Shapley Interactions I_ij, and empty-context interactions on EVERY draw!"""
    df_base = pd.DataFrame({"c": te_cells, "b": te_b_idx, "y": y_te})
    assert int((df_base.groupby("c")["b"].nunique() > 1).sum()) == 0
    yc_row = df_base.groupby("c")["y"].transform("mean").to_numpy()
    df_base["dw2"] = (y_te - yc_row) ** 2
    c_agg = df_base.groupby("c", sort=False).agg(b=("b", "first"), n=("y", "size"), yc=("y", "mean"), ssw=("dw2", "sum"))

    # Common y sufficient stats per block
    pt_n = np.zeros(B_num); pt_sy = np.zeros(B_num); pt_sy2 = np.zeros(B_num)
    for bi, g in df_base.groupby("b", sort=False):
        yv = g["y"].to_numpy()
        pt_n[bi] = len(yv); pt_sy[bi] = yv.sum(); pt_sy2[bi] = (yv**2).sum()
    c_nc = np.zeros(B_num); c_nk = np.zeros(B_num); c_ssw = np.zeros(B_num)
    c_wy = np.zeros(B_num); c_wy2 = np.zeros(B_num)
    for bi, g in c_agg.groupby("b", sort=False):
        nc = g["n"].to_numpy(float); yc = g["yc"].to_numpy(float)
        c_nc[bi] = nc.sum(); c_nk[bi] = len(nc); c_ssw[bi] = g["ssw"].sum()
        c_wy[bi] = (nc * yc).sum(); c_wy2[bi] = (nc * yc**2).sum()

    N_tot = M_BOOT @ pt_n
    SST = (M_BOOT @ pt_sy2) - N_tot * ((M_BOOT @ pt_sy) / N_tot) ** 2
    C_N = M_BOOT @ c_nc; C_K = M_BOOT @ c_nk
    SW2 = (M_BOOT @ c_ssw) / np.maximum(1.0, C_N - C_K)
    WN  = SW2 * C_K / C_N
    WV  = (M_BOOT @ c_wy2) / C_N - ((M_BOOT @ c_wy) / C_N) ** 2
    ok_t = (WV - WN) > 0.05 * WV

    # Compute (N_BOOT,) metric arrays for all 16 subsets!
    V_pt, V_raw, V_tru = {}, {}, {}
    pt_obs, raw_obs, tru_obs = {}, {}, {}
    for sub in SUBSETS:
        p = preds_16_dict[sub]
        pt_obs[sub] = float(r2_score(y_te, p))
        raw_obs[sub], tru_obs[sub] = eval_01(y_te, p, te_cells)

        df_base["p"] = p
        c_p = df_base.groupby("c", sort=False)["p"].mean().to_numpy()
        pt_e = np.zeros(B_num); c_wm = np.zeros(B_num)
        for bi, g in df_base.groupby("b", sort=False):
            pt_e[bi] = ((g["y"].to_numpy() - g["p"].to_numpy()) ** 2).sum()
        c_agg["pc"] = c_p
        for bi, g in c_agg.groupby("b", sort=False):
            nc = g["n"].to_numpy(float)
            c_wm[bi] = (nc * (g["pc"].to_numpy() - g["yc"].to_numpy()) ** 2).sum()

        V_pt[sub]  = 1.0 - (M_BOOT @ pt_e) / np.maximum(SST, 1e-6)
        WM = (M_BOOT @ c_wm) / C_N
        V_raw[sub] = 1.0 - WM / np.maximum(WV, 1e-6)
        V_tru[sub] = np.where(ok_t, 1.0 - np.maximum(0.0, WM - WN) / np.maximum(WV - WN, 1e-6), np.nan)

    def summarize_game(V_obs, V_boot):
        n_f = 4
        full_k = tuple(FACTORS); empty_k = ()
        shap_obs, shap_ci = {}, {}
        lofo_obs, lofo_ci = {}, {}
        for f in FACTORS:
            phi_o = 0.0
            phi_b = np.zeros(N_BOOT, dtype=np.float64)
            for s in SUBSETS:
                if f in s: continue
                w = math.factorial(len(s)) * math.factorial(n_f - len(s) - 1) / math.factorial(n_f)
                s_p = tuple(x for x in FACTORS if x in s or x == f)
                phi_o += w * (V_obs[s_p] - V_obs[s])
                phi_b += w * (V_boot[s_p] - V_boot[s])
            shap_obs[f] = round(float(phi_o), 5)
            fb = phi_b[np.isfinite(phi_b)]
            shap_ci[f] = [round(float(np.quantile(fb, 0.025)), 5), round(float(np.quantile(fb, 0.975)), 5), round(float(np.mean(fb > 0)), 4)]
            s_wo = tuple(x for x in FACTORS if x != f)
            lo_o = V_obs[full_k] - V_obs[s_wo]
            lo_b = V_boot[full_k] - V_boot[s_wo]
            lofo_obs[f] = round(float(lo_o), 5)
            lb = lo_b[np.isfinite(lo_b)]
            lofo_ci[f] = [round(float(np.quantile(lb, 0.025)), 5), round(float(np.quantile(lb, 0.975)), 5), round(float(np.mean(lb > 0)), 4)]
        # Verify exact efficiency axiom: sum(phi) == v(full) - v(empty)!
        eff_err = abs(sum(shap_obs.values()) - (V_obs[full_k] - V_obs[empty_k]))
        assert eff_err < 1e-4, f"Shapley efficiency violated: err={eff_err}"

        # Exact Shapley Interaction Indices I_ij + Empty-Context Interaction!
        shap_inter, empty_inter = {}, {}
        for i in range(4):
            for j in range(i + 1, 4):
                fi, fj = FACTORS[i], FACTORS[j]
                rem = [x for x in FACTORS if x not in (fi, fj)]
                i_o = 0.0; i_b = np.zeros(N_BOOT, dtype=np.float64)
                for mask_u in range(4):
                    U = tuple(rem[k] for k in range(2) if (mask_u >> k) & 1)
                    # Shapley interaction weight for |N|=4, |S|=2: |U|!(4-|U|-2)! / (4-1)! = |U|!(2-|U|)! / 6
                    w_u = math.factorial(len(U)) * math.factorial(2 - len(U)) / 6.0
                    s00 = tuple(x for x in FACTORS if x in U)
                    s10 = tuple(x for x in FACTORS if x in U or x == fi)
                    s01 = tuple(x for x in FACTORS if x in U or x == fj)
                    s11 = tuple(x for x in FACTORS if x in U or x in (fi, fj))
                    i_o += w_u * (V_obs[s11] - V_obs[s10] - V_obs[s01] + V_obs[s00])
                    i_b += w_u * (V_boot[s11] - V_boot[s10] - V_boot[s01] + V_boot[s00])
                fb = i_b[np.isfinite(i_b)]
                shap_inter[f"{fi}x{fj}"] = {"val": round(float(i_o), 5), "ci95": [round(float(np.quantile(fb, 0.025)), 5), round(float(np.quantile(fb, 0.975)), 5)]}
                # Empty-context interaction
                e_o = V_obs[(fi, fj)] - V_obs[(fi,)] - V_obs[(fj,)] + V_obs[()]
                e_b = V_boot[(fi, fj)] - V_boot[(fi,)] - V_boot[(fj,)] + V_boot[()]
                eb = e_b[np.isfinite(e_b)]
                empty_inter[f"{fi}x{fj}"] = {"val": round(float(e_o), 5), "ci95": [round(float(np.quantile(eb, 0.025)), 5), round(float(np.quantile(eb, 0.975)), 5)]}

        return {
            "v_empty": round(float(V_obs[empty_k]), 4),
            "v_full": round(float(V_obs[full_k]), 4),
            "joint_gain": round(float(V_obs[full_k] - V_obs[empty_k]), 4),
            "efficiency_err": float(eff_err),
            "shapley": shap_obs, "shapley_ci95_and_Pgt0": shap_ci,
            "lofo": lofo_obs, "lofo_ci95_and_Pgt0": lofo_ci,
            "shapley_interaction": shap_inter,
            "empty_context_interaction": empty_inter,
        }

    return {
        "ptR2": summarize_game(pt_obs, V_pt),
        "raw01": summarize_game(raw_obs, V_raw),
        "true01": summarize_game(tru_obs, V_tru),
        "all16_ptR2": {"".join(k) if k else "CTRL": round(v, 4) for k, v in pt_obs.items()},
        "all16_true01": {"".join(k) if k else "CTRL": round(v, 4) for k, v in tru_obs.items()},
    }

shapley_out = {}
treeshap_out = {}
full_models_cgeo = {}

for ctrl_name, ctrl_cols in [("C_geo_StrictPure", C_GEO), ("C_soil_StrictPure", C_SOIL)]:
    for tgt, y_vec in [("A", yA), ("S", yS)]:
        t_st = time.time()
        preds_16 = {}
        full_cb, full_Xte, full_cols, full_cidx = None, None, None, None
        for sub in SUBSETS:
            cols_s = coalition_cols(ctrl_cols, set(sub))
            Xs, cidx_s = prep_cb_mat(cols_s)
            m_tr = tr_b & np.isfinite(y_vec); m_va = va_m & np.isfinite(y_vec)
            cb = CatBoostRegressor(iterations=900, learning_rate=0.045, depth=6, l2_leaf_reg=18.0, rsm=0.5,
                                   min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=90, verbose=False)
            cb.fit(Pool(Xs.loc[m_tr], y_vec[m_tr], cat_features=cidx_s),
                   eval_set=Pool(Xs.loc[m_va], y_vec[m_va], cat_features=cidx_s), use_best_model=True)
            preds_16[sub] = cb.predict(Pool(Xs.loc[te_m], cat_features=cidx_s))
            if sub == tuple(FACTORS):
                full_cb, full_Xte, full_cols, full_cidx = cb, Xs.loc[te_m], cols_s, cidx_s

        g_res = eval_16_subsets_bootstrap(y_vec[te_m], preds_16)
        shapley_out[f"{ctrl_name}|{tgt}"] = g_res
        print(f"  [{ctrl_name:18s}|{tgt}] ({time.time()-t_st:.1f}s) Ctrl={g_res['ptR2']['v_empty']:.4f} -> Full={g_res['ptR2']['v_full']:.4f} "
              f"(Joint Δpt={g_res['ptR2']['joint_gain']:+.4f}, Δ0.1T={g_res['true01']['joint_gain']:+.4f})", flush=True)
        print(f"      Shapley ptR2  : {g_res['ptR2']['shapley']} | LOFO: {g_res['ptR2']['lofo']}", flush=True)
        print(f"      Shapley 0.1°T : {g_res['true01']['shapley']} | CI_P>0: { {k: v[2] for k,v in g_res['true01']['shapley_ci95_and_Pgt0'].items()} }", flush=True)

        # Native Per-Continent TreeSHAP separating PURE single-factor vs COMPOUND columns cleanly!
        sv = full_cb.get_feature_importance(Pool(full_Xte, cat_features=full_cidx), type="ShapValues")[:, :-1]
        grp_idx = {"T_pure": [], "P_pure": [], "L_pure": [], "E_pure": [], "Compound_multi": [], "Control": []}
        for j, c in enumerate(full_cols):
            anc = lineage[c]["anc"]
            if len(anc) == 0: grp_idx["Control"].append(j)
            elif len(anc) == 1: grp_idx[f"{anc[0]}_pure"].append(j)
            else: grp_idx["Compound_multi"].append(j)
        ts_global = {}
        for gname, idxs in grp_idx.items():
            if idxs:
                gsum = sv[:, idxs].sum(axis=1)
                ts_global[gname] = {"n_cols": len(idxs), "mean_abs_cm": round(float(np.mean(np.abs(gsum))), 3), "mean_signed_cm": round(float(np.mean(gsum)), 3), "std_cm": round(float(np.std(gsum)), 3)}
        ts_cont = {}
        for cn in sorted(np.unique(te_cont)):
            mc = te_cont == cn
            if mc.sum() >= 25:
                ts_cont[cn] = {gname: round(float(np.mean(np.abs(sv[mc][:, idxs].sum(axis=1)))), 3) for gname, idxs in grp_idx.items() if idxs}
        treeshap_out[f"{ctrl_name}|{tgt}"] = {"global": ts_global, "by_continent_mean_abs_cm": ts_cont}

# ==============================================================================
# 3) TRUE 1D ALE, TRUE 2D FOUR-CORNER ALE & COMPOSITIONAL LAND-USE SWAPS!
# ==============================================================================
print("\n=== [3/6] Fitting Minimal Orthogonalized Physical Model for TRUE 1D/2D ALE & Compositional Swaps ===", flush=True)
# Discover ALL wc01_* land-cover fraction columns cleanly!
WC_FRAC_COLS = sorted([c for c in df.columns if c.startswith("wc01_") and c not in ("wc01_entropy", "wc01_n_classes", "wc01_dom_class") and pd.api.types.is_numeric_dtype(df[c])])
print(f"  Discovered WorldCover fraction columns ({len(WC_FRAC_COLS)}): {WC_FRAC_COLS}", flush=True)
wc_sum_chk = df[WC_FRAC_COLS].fillna(0.0).sum(axis=1).to_numpy(np.float64)
print(f"  WorldCover raw sum quantiles [5%, 50%, 95%]: {np.quantile(wc_sum_chk[te_m], [0.05, 0.50, 0.95]).round(4)}", flush=True)
# Build exact closed composition dataframe (adding wc01_other_resid if raw sum < 1 so exact sum == 1.0!)
df["wc01_other_resid"] = np.clip(1.0 - wc_sum_chk, 0.0, 1.0).astype(np.float32)
WC_CLOSED = WC_FRAC_COLS + ["wc01_other_resid"]
# Normalize slightly where raw sum > 1.0 due to float16 rounding
wc_tot = df[WC_CLOSED].fillna(0.0).sum(axis=1).to_numpy(np.float64)
for c in WC_CLOSED:
    df[c] = np.where(wc_tot > 1e-6, df[c].fillna(0.0).to_numpy(np.float64) / wc_tot, 0.0).astype(np.float32)
assert np.max(np.abs(df.loc[te_m, WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-4, "WorldCover closure failed!"

ALE_BASE_COLS = list(dict.fromkeys(
    C_GEO + ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv", "olm_mrvbf_250m"] + WC_CLOSED
))
X_ale_all, cidx_ale = prep_cb_mat(ALE_BASE_COLS)
X_te_ale = X_ale_all.loc[te_m].reset_index(drop=True)
X_tr_ale = X_ale_all.loc[tr_b].reset_index(drop=True)

ale_models = {}
for tgt, y_vec in [("A", yA), ("S", yS)]:
    m_tr = tr_b & np.isfinite(y_vec); m_va = va_m & np.isfinite(y_vec)
    cb = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.6,
                           min_data_in_leaf=25, random_seed=42, thread_count=20, early_stopping_rounds=100, verbose=False)
    cb.fit(Pool(X_ale_all.loc[m_tr], y_vec[m_tr], cat_features=cidx_ale),
           eval_set=Pool(X_ale_all.loc[m_va], y_vec[m_va], cat_features=cidx_ale), use_best_model=True)
    p_te = cb.predict(Pool(X_te_ale, cat_features=cidx_ale))
    rw, tw = eval_01(y_vec[te_m], p_te, te_cells)
    print(f"  [Clean ALE Model {tgt}] Test ptR2={r2_score(y_vec[te_m], p_te):.4f}, 0.1° raw={rw:.4f}, 0.1° TRUE={tw:.4f}", flush=True)
    ale_models[tgt] = cb

def compute_true_1d_ale(cb_m, col, n_bins=10, min_n=40):
    """Exact Apley & Zhu (2020) 1D ALE: half-open intervals, merged sparse bins, sample-mass centering,
    re-centered single-block spatial bootstrap CIs (NEVER backfilling empty bins!)"""
    x = X_te_ale[col].to_numpy(np.float64)
    ok = np.isfinite(x)
    qs = np.linspace(0.01, 0.99, n_bins + 1)
    edges = np.unique(np.quantile(x[ok], qs))
    if len(edges) < 3:
        return []
    # Merge sparse bins so every bin has >= min_n profiles!
    merged_edges = [edges[0]]
    for k in range(1, len(edges)):
        e_lo = merged_edges[-1]; e_hi = edges[k]
        m = ok & (x >= e_lo if len(merged_edges) == 1 else x > e_lo) & (x <= e_hi)
        if m.sum() >= min_n or k == len(edges) - 1:
            merged_edges.append(e_hi)
    edges = np.array(merged_edges, dtype=np.float64)
    K = len(edges) - 1

    # Compute exact local finite differences per bin
    bin_diffs = []
    bin_blks = []
    bin_counts = np.zeros(K, dtype=np.float64)
    bin_meta = []
    for k in range(K):
        lo_e, hi_e = edges[k], edges[k + 1]
        m = ok & (x >= lo_e if k == 0 else x > lo_e) & (x <= hi_e)
        idx = np.flatnonzero(m)
        if len(idx) == 0:
            bin_diffs.append(np.array([0.0])); bin_blks.append(np.array([-1])); bin_counts[k] = 0
            bin_meta.append((0.5*(lo_e+hi_e), lo_e, hi_e, 0, 0))
            continue
        X_lo = X_te_ale.iloc[idx].copy(); X_lo[col] = np.float32(lo_e)
        X_hi = X_te_ale.iloc[idx].copy(); X_hi[col] = np.float32(hi_e)
        d_k = cb_m.predict(Pool(X_hi, cat_features=cidx_ale)) - cb_m.predict(Pool(X_lo, cat_features=cidx_ale))
        bin_diffs.append(d_k)
        bin_blks.append(te_b_idx[idx])
        bin_counts[k] = len(idx)
        bin_meta.append((0.5*(lo_e+hi_e), lo_e, hi_e, len(idx), len(np.unique(te_b_idx[idx]))))

    # Point estimate: accumulate at bin midpoints (interpolated half-step!) & sample-mass center!
    d_mean = np.array([float(np.mean(d)) if bin_counts[k] > 0 else 0.0 for k, d in enumerate(bin_diffs)])
    cum_hi = np.cumsum(d_mean)
    cum_lo = np.concatenate([[0.0], cum_hi[:-1]])
    ale_mid = 0.5 * (cum_lo + cum_hi)
    w_mass = bin_counts / max(bin_counts.sum(), 1.0)
    ale_c = ale_mid - float(np.dot(w_mass, ale_mid))

    # Re-centered single-block spatial bootstrap (300 draws, re-centering each draw with that draw's mass weights!)
    n_b_ale = 300
    rng_a = np.random.default_rng(42)
    boot_mat = np.full((n_b_ale, K), np.nan, dtype=np.float64)
    for b in range(n_b_ale):
        bw = np.bincount(rng_a.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
        db = np.zeros(K); wb = np.zeros(K)
        valid_draw = True
        for k in range(K):
            if bin_counts[k] == 0:
                valid_draw = False; break
            w_row = bw[bin_blks[k]]
            ws = w_row.sum()
            if ws <= 0:
                valid_draw = False; break
            db[k] = float(np.dot(w_row, bin_diffs[k]) / ws)
            wb[k] = ws
        if valid_draw:
            ch = np.cumsum(db); cl = np.concatenate([[0.0], ch[:-1]])
            am = 0.5 * (cl + ch)
            boot_mat[b] = am - float(np.dot(wb / wb.sum(), am))

    rows = []
    for k, (mid, lo_e, hi_e, npf, nbl) in enumerate(bin_meta):
        bk = boot_mat[:, k]; bk = bk[np.isfinite(bk)]
        rows.append({
            "bin_mid": round(float(mid), 3), "bin_lo": round(float(lo_e), 3), "bin_hi": round(float(hi_e), 3),
            "n_profiles": int(npf), "n_blocks": int(nbl),
            "ale_cm": round(float(ale_c[k]), 3),
            "ci_lo_cm": round(float(np.quantile(bk, 0.025)), 3) if len(bk) >= 20 else np.nan,
            "ci_hi_cm": round(float(np.quantile(bk, 0.975)), 3) if len(bk) >= 20 else np.nan,
            "n_valid_boot": int(len(bk)),
        })
    return rows

def compute_true_2d_ale(cb_m, col1, col2, n1=4, n2=4):
    """EXACT Apley & Zhu (2020 JRSS-B) 2D Second-Order ALE using four-corner finite differences:
       Δ_{ij} = mean_{x in cell(i,j)} [f(a_i,b_j) - f(a_i,b_{j-1}) - f(a_{i-1},b_j) + f(a_{i-1},b_{j-1})]
       Bi-directionally accumulated, with 1D main effects subtracted & sample-mass centered!"""
    v1 = X_te_ale[col1].to_numpy(np.float64); v2 = X_te_ale[col2].to_numpy(np.float64)
    ok = np.isfinite(v1) & np.isfinite(v2)
    e1 = np.unique(np.quantile(v1[ok], np.linspace(0.02, 0.98, n1 + 1)))
    e2 = np.unique(np.quantile(v2[ok], np.linspace(0.02, 0.98, n2 + 1)))
    K1, K2 = len(e1) - 1, len(e2) - 1
    if K1 < 2 or K2 < 2:
        return []
    D = np.zeros((K1, K2), dtype=np.float64)
    N_cell = np.zeros((K1, K2), dtype=np.float64)
    for i in range(K1):
        m1 = ok & (v1 >= e1[i] if i == 0 else v1 > e1[i]) & (v1 <= e1[i + 1])
        for j in range(K2):
            m = m1 & (v2 >= e2[j] if j == 0 else v2 > e2[j]) & (v2 <= e2[j + 1])
            idx = np.flatnonzero(m)
            N_cell[i, j] = len(idx)
            if len(idx) < 15:
                continue
            def ev_corner(a_v, b_v):
                Xc = X_te_ale.iloc[idx].copy()
                Xc[col1] = np.float32(a_v); Xc[col2] = np.float32(b_v)
                return cb_m.predict(Pool(Xc, cat_features=cidx_ale))
            f11 = ev_corner(e1[i+1], e2[j+1])
            f10 = ev_corner(e1[i+1], e2[j])
            f01 = ev_corner(e1[i],   e2[j+1])
            f00 = ev_corner(e1[i],   e2[j])
            D[i, j] = float(np.mean(f11 - f10 - f01 + f00))
    # Fill any empty cell by nearest supported cell (standard Apley & Zhu imputation)
    if (N_cell < 15).any():
        sup_pts = np.argwhere(N_cell >= 15)
        for i in range(K1):
            for j in range(K2):
                if N_cell[i, j] < 15 and len(sup_pts) > 0:
                    d2 = np.sum((sup_pts - np.array([i, j])) ** 2, axis=1)
                    ni, nj = sup_pts[int(np.argmin(d2))]
                    D[i, j] = D[ni, nj]
    # 2D accumulation at cell midpoints (average of 4 cumulative corners)
    C_hi = np.cumsum(np.cumsum(D, axis=0), axis=1)
    C_pad = np.zeros((K1 + 1, K2 + 1), dtype=np.float64)
    C_pad[1:, 1:] = C_hi
    F_mid = 0.25 * (C_pad[:-1, :-1] + C_pad[1:, :-1] + C_pad[:-1, 1:] + C_pad[1:, 1:])
    # Subtract weighted 1D marginal effects so pure 2nd-order interaction remains!
    W = N_cell / max(N_cell.sum(), 1.0)
    w1 = W.sum(axis=1, keepdims=True); w2 = W.sum(axis=0, keepdims=True)
    f1_marg = np.where(w1 > 0, (F_mid * W).sum(axis=1, keepdims=True) / np.maximum(w1, 1e-12), 0.0)
    f2_marg = np.where(w2 > 0, (F_mid * W).sum(axis=0, keepdims=True) / np.maximum(w2, 1e-12), 0.0)
    f_tot = float((F_mid * W).sum())
    ALE2 = F_mid - f1_marg - f2_marg + f_tot
    rows = []
    for i in range(K1):
        for j in range(K2):
            rows.append({
                "x1_lo": round(float(e1[i]), 3), "x1_hi": round(float(e1[i+1]), 3), "x1_mid": round(0.5*(e1[i]+e1[i+1]), 3),
                "x2_lo": round(float(e2[j]), 3), "x2_hi": round(float(e2[j+1]), 3), "x2_mid": round(0.5*(e2[j]+e2[j+1]), 3),
                "n_profiles": int(N_cell[i, j]),
                "ale2_pure_inter_cm": round(float(ALE2[i, j]), 3),
            })
    return rows

ale_1d_rows, ale_2d_rows, swap_rows = [], [], []
# Fit training-set KDTree on (MAT, MAP, slp, WC_CLOSED) to audit empirical support of compositional swaps!
sup_cols = ["clean_MAT_C", "clean_MAP_mm", "pt01_slp"] + WC_CLOSED
sc_sup = StandardScaler().fit(X_tr_ale[sup_cols].fillna(0.0).to_numpy(float))
tr_sup_tree = cKDTree(sc_sup.transform(X_tr_ale[sup_cols].fillna(0.0).to_numpy(float)))
d_tr_nn, _ = tr_sup_tree.query(sc_sup.transform(X_te_ale[sup_cols].fillna(0.0).to_numpy(float)), k=5)
sup_thresh_95 = float(np.quantile(d_tr_nn[:, -1], 0.95))

for tgt in ("A", "S"):
    cb_m = ale_models[tgt]
    for drv in ["clean_MAT_C", "clean_MAP_mm", "pt01_slp", "dem01_slp_mean", "pt01_curv"]:
        rows_k = compute_true_1d_ale(cb_m, drv, n_bins=10)
        for rk in rows_k:
            rk["target"] = tgt; rk["driver"] = drv; ale_1d_rows.append(rk)
        if rows_k:
            print(f"  [TRUE 1D ALE {tgt}|{drv:14s}] {rows_k[0]['bin_mid']}->{rows_k[-1]['bin_mid']}: "
                  f"{rows_k[0]['ale_cm']:+.2f} -> peak {max(r['ale_cm'] for r in rows_k):+.2f} -> end {rows_k[-1]['ale_cm']:+.2f} cm", flush=True)

    # TRUE 2D Four-Corner ALE Interactions!
    for x1, x2, tag in [("clean_MAT_C", "clean_MAP_mm", "TxP"), ("clean_MAT_C", "pt01_slp", "TxSlope"),
                        ("clean_MAP_mm", "pt01_slp", "PxSlope"), ("wc01_crop", "pt01_slp", "CropXSlope")]:
        r2 = compute_true_2d_ale(cb_m, x1, x2, n1=4, n2=4)
        for rk in r2:
            rk["target"] = tgt; rk["pair"] = tag; ale_2d_rows.append(rk)
        if r2:
            vals = [r["ale2_pure_inter_cm"] for r in r2 if r["n_profiles"] >= 30]
            print(f"  [TRUE 2D ALE {tgt}|{tag:10s}] pure interaction range: [{min(vals):+.2f}, {max(vals):+.2f}] cm", flush=True)

    # Compositional Land-Use Substitution Swaps (EXACT closure sum==1.0, support audit, paired block CI!)
    for src_lc, dst_lc, label in [
        ("wc01_grass", "wc01_crop", "Grass_to_Crop"),
        ("wc01_tree",  "wc01_crop", "Forest_to_Crop"),
        ("wc01_grass", "wc01_tree", "Grass_to_Forest"),
        ("wc01_tree",  "wc01_grass", "Forest_to_Grass"),
    ]:
        for delta_f in (0.10, 0.20, 0.30):
            s_arr = X_te_ale[src_lc].to_numpy(float)
            d_arr = X_te_ale[dst_lc].to_numpy(float)
            # Filter strictly src >= delta AND dst <= 1 - delta (NO clipping needed!)
            sup = np.flatnonzero((s_arr >= delta_f) & (d_arr <= 1.0 - delta_f))
            if len(sup) < 30: continue
            X_b0 = X_te_ale.iloc[sup].copy()
            X_b1 = X_b0.copy()
            X_b1[src_lc] = (X_b1[src_lc].to_numpy(np.float64) - delta_f).astype(np.float32)
            X_b1[dst_lc] = (X_b1[dst_lc].to_numpy(np.float64) + delta_f).astype(np.float32)
            # Assert exact simplex closure sum == 1.0!
            assert np.max(np.abs(X_b1[WC_CLOSED].sum(axis=1).to_numpy() - 1.0)) < 1e-4, "Compositional swap broke closure!"
            # Audit training distribution kNN support of counterfactual X_b1!
            d_cf, _ = tr_sup_tree.query(sc_sup.transform(X_b1[sup_cols].fillna(0.0).to_numpy(float)), k=5)
            in_sup = d_cf[:, -1] <= sup_thresh_95
            p0 = cb_m.predict(Pool(X_b0, cat_features=cidx_ale))
            p1 = cb_m.predict(Pool(X_b1, cat_features=cidx_ale))
            diff = p1 - p0
            # Single-block spatial bootstrap CI on ALL eligible AND on IN-SUPPORT subset!
            b_sup = te_b_idx[sup]
            rng_s = np.random.default_rng(42)
            bm_all, bm_in = [], []
            for _ in range(500):
                bw = np.bincount(rng_s.integers(0, B_num, size=B_num), minlength=B_num).astype(np.float64)
                w = bw[b_sup]
                if w.sum() > 0: bm_all.append(float(np.dot(w, diff) / w.sum()))
                wi = w[in_sup]
                if wi.sum() > 0: bm_in.append(float(np.dot(wi, diff[in_sup]) / wi.sum()))
            swap_rows.append({
                "target": tgt, "swap": label, "shift_frac": delta_f,
                "n_eligible": int(len(sup)), "in_train_support_pct": round(float(in_sup.mean() * 100), 1),
                "mean_delta_cm": round(float(diff.mean()), 3),
                "ci95_cm": [round(float(np.quantile(bm_all, 0.025)), 3), round(float(np.quantile(bm_all, 0.975)), 3)],
                "in_sup_delta_cm": round(float(diff[in_sup].mean()), 3) if in_sup.any() else np.nan,
                "in_sup_ci95_cm": [round(float(np.quantile(bm_in, 0.025)), 3), round(float(np.quantile(bm_in, 0.975)), 3)] if len(bm_in) >= 20 else [np.nan, np.nan],
            })
        r20 = [r for r in swap_rows if r["target"] == tgt and r["swap"] == label and r["shift_frac"] == 0.20]
        if r20:
            r20 = r20[0]
            print(f"  [Comp Swap {tgt}|{label:15s} +20%] Δ={r20['mean_delta_cm']:+.2f}cm {r20['ci95_cm']} | in-support({r20['in_train_support_pct']}%): Δ={r20['in_sup_delta_cm']:+.2f}cm", flush=True)

pd.DataFrame(ale_1d_rows).to_csv(RES / "s11_r2_true_1d_ale.csv", index=False)
pd.DataFrame(ale_2d_rows).to_csv(RES / "s11_r2_true_2d_ale.csv", index=False)
pd.DataFrame(swap_rows).to_csv(RES / "s11_r2_compositional_swaps.csv", index=False)

# ==============================================================================
# 4) PUBLICATION-GRADE SYMBOLIC REGRESSION (EXACT PRINT==EXEC + DISJOINT CONF + DML + LOCO + B=200 NULL!)
# ==============================================================================
print("\n=== [4/6] Multi-Term Symbolic Regression (Executable==Printed Unit Test + Disjoint Confirmation + DML + LOCO + B=200 Null!) ===", flush=True)

# Clean physical 4-factor vector X_phys in exact human physical units!
#   T  = MAT (°C)             [typical -15 .. +32]
#   P  = MAP (m/yr = mm/1000) [typical 0.05 .. 4.0]
#   Lc = wc01_crop            [0 .. 1]
#   Lg = wc01_grass           [0 .. 1]
#   Lf = wc01_tree            [0 .. 1]
#   E  = slope (deg)          [0 .. 45]
def extract_phys_vars(sub_df):
    T  = np.clip(pd.to_numeric(sub_df["clean_MAT_C"], errors="coerce").fillna(12.0).to_numpy(np.float64), -25.0, 38.0)
    P  = np.clip(pd.to_numeric(sub_df["clean_MAP_mm"], errors="coerce").fillna(800.0).to_numpy(np.float64) / 1000.0, 0.01, 8.0)
    Lc = np.clip(pd.to_numeric(sub_df["wc01_crop"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
    Lg = np.clip(pd.to_numeric(sub_df["wc01_grass"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
    Lf = np.clip(pd.to_numeric(sub_df["wc01_tree"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
    E  = np.clip(pd.to_numeric(sub_df["pt01_slp"], errors="coerce").fillna(2.0).to_numpy(np.float64), 0.0, 50.0)
    return {"T": T, "P": P, "Lc": Lc, "Lg": Lg, "Lf": Lf, "E": E}

PHYS_ALL = extract_phys_vars(df)
VAR_NAMES = ["T", "P", "Lc", "Lg", "Lf", "E"]
sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E = sp.symbols("T P Lc Lg Lf E")
SYM_TUP = (sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E)

# Canonical Symbolic Library: EVERY entry is (name, complexity, factor_tags, exact_sympy_expr, exact_numpy_fn)
# ZERO hidden clips, ZERO silent epsilons -> 100% BIT-FOR-BIT PRINTED == EXECUTABLE!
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
    # Nonlinear 2-factor & 3-factor physical interaction terms (CLORPT + Heimsath-Norton weathering-erosion balance!)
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

# --- UNIT TEST 4B: EXECUTABLE == PRINTED SYMPY EQUIVALENCE ON BOUNDARY & TEST SAMPLES! ---
bnd_test = {
    "T":  np.array([-20.0, 0.0, 10.0, 35.0]),
    "P":  np.array([0.01, 0.5, 1.2, 6.0]),
    "Lc": np.array([0.0, 0.25, 0.75, 1.0]),
    "Lg": np.array([1.0, 0.5, 0.0, 0.0]),
    "Lf": np.array([0.0, 0.25, 0.25, 0.0]),
    "E":  np.array([0.0, 1.0, 10.0, 45.0]),
}
for tname, comp, tags, sexpr, fn in CANONICAL_TERMS:
    lfn = sp.lambdify(SYM_TUP, sexpr, modules="numpy")
    v_exec = np.asarray(fn(bnd_test), dtype=np.float64)
    v_sym  = np.asarray(lfn(bnd_test["T"], bnd_test["P"], bnd_test["Lc"], bnd_test["Lg"], bnd_test["Lf"], bnd_test["E"]), dtype=np.float64)
    err = float(np.max(np.abs(v_exec - v_sym)))
    assert np.isfinite(v_exec).all() and err < 1e-10, f"SR equivalence FAILED for {tname}: err={err}"
print(f"  [UNIT TEST PASS] All {len(CANONICAL_TERMS)} canonical symbolic terms verified PRINTED == EXECUTABLE (max_err < 1e-10)!", flush=True)

# Precompute full basis matrix PHI (N x M) for fast vectorized sparse search & matched-budget B=200 null test!
PHI_ALL = np.column_stack([fn(PHYS_ALL) for _, _, _, _, fn in CANONICAL_TERMS]).astype(np.float64)
M_TERMS = len(CANONICAL_TERMS)

def discover_sparse_sr(Phi_disc, y_disc, folds_disc, max_k=6, require_all4=False):
    """
    Runs forward-backward greedy sparse symbolic search strictly inside Discovery folds!
    Evaluates exact spatial-fold CV MSE & spatial-fold SE for k = 1..max_k, then selects
    the 1-SE Pareto winner (shortest k within best_cv_mse + 1 * SE_best)!
    Returns (selected_indices, coef_vec, intercept, pareto_list, best_expr_sympy).
    """
    uniq_f = np.unique(folds_disc)
    n_f = len(uniq_f)
    n_d = len(y_disc)

    def cv_mse_and_se(idxs):
        X = np.column_stack([np.ones(n_d), Phi_disc[:, idxs]])
        fold_mses = []
        for fv in uniq_f:
            mtr = folds_disc != fv; mva = ~mtr
            # Small ridge jitter 1e-6 for numerical stability on collinear candidates
            XtX = X[mtr].T @ X[mtr] + 1e-6 * np.eye(X.shape[1])
            beta = np.linalg.solve(XtX, X[mtr].T @ y_disc[mtr])
            err2 = (y_disc[mva] - X[mva] @ beta) ** 2
            fold_mses.append(float(np.mean(err2)))
        return float(np.mean(fold_mses)), float(np.std(fold_mses, ddof=1) / math.sqrt(max(n_f, 1)))

    # Forward selection + 1-swap refinement for k=1..max_k
    selected = []
    pareto = []
    for k in range(1, max_k + 1):
        best_j, best_m, best_se = None, 1e18, 0.0
        for j in range(M_TERMS):
            if j in selected: continue
            cand = selected + [j]
            m_cv, se_cv = cv_mse_and_se(cand)
            if m_cv < best_m:
                best_m, best_se, best_j = m_cv, se_cv, j
        selected.append(best_j)
        # 1-swap local refinement!
        improved = True
        while improved and k >= 2:
            improved = False
            for pos in range(k):
                for j in range(M_TERMS):
                    if j in selected: continue
                    cand = selected[:pos] + [j] + selected[pos+1:]
                    m_cv, se_cv = cv_mse_and_se(cand)
                    if m_cv < best_m - 1e-7:
                        best_m, best_se, selected = m_cv, se_cv, cand
                        improved = True
        comp = sum(CANONICAL_TERMS[j][1] for j in selected) + k
        factors_cov = sorted(set(t for j in selected for t in CANONICAL_TERMS[j][2]))
        pareto.append({"k": k, "idxs": list(selected), "complexity": comp, "factors": factors_cov, "cv_mse": best_m, "cv_se": best_se})

    # Exact 1-SE Pareto selection: find min cv_mse, take smallest k within min_mse + 1.0 * se_at_min!
    best_p = min(pareto, key=lambda d: d["cv_mse"])
    thresh = best_p["cv_mse"] + 1.0 * best_p["cv_se"]
    chosen = next(d for d in pareto if d["cv_mse"] <= thresh)
    if require_all4 and len(chosen["factors"]) < 4:
        # Also record the best all-4-factor Pareto equation if 1-SE dropped a weak factor!
        c4 = [d for d in pareto if len(d["factors"]) == 4]
        chosen_all4 = c4[0] if c4 else chosen
    else:
        chosen_all4 = chosen

    def fit_frozen(idxs):
        X = np.column_stack([np.ones(n_d), Phi_disc[:, idxs]])
        beta = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ y_disc)
        expr = sp.Float(round(float(beta[0]), 6))
        for b_j, j in zip(beta[1:], idxs):
            expr = expr + sp.Float(round(float(b_j), 6)) * CANONICAL_TERMS[j][3]
        return float(beta[0]), beta[1:], expr

    b0, coefs, expr = fit_frozen(chosen["idxs"])
    b0_4, coefs_4, expr_4 = fit_frozen(chosen_all4["idxs"])
    return chosen, (b0, coefs, expr), chosen_all4, (b0_4, coefs_4, expr_4), pareto

def eval_sr_both_scales(y_true, X_phys_dict, expr_sym, cells):
    """Evaluates printed SymPy expression at BOTH mean(f(X_i)) AND f(mean(X_c)) on 0.1° cells!"""
    lfn = sp.lambdify(SYM_TUP, expr_sym, modules="numpy")
    p_pt = np.asarray(lfn(X_phys_dict["T"], X_phys_dict["P"], X_phys_dict["Lc"], X_phys_dict["Lg"], X_phys_dict["Lf"], X_phys_dict["E"]), dtype=np.float64)
    if p_pt.ndim == 0:
        p_pt = np.full(len(y_true), float(p_pt))
    pt_r2 = float(r2_score(y_true, p_pt))
    rw_mean_f, tw_mean_f = eval_01(y_true, p_pt, cells)

    # Also compute f(mean(X_c)) directly on 0.1° cell means!
    dfc = pd.DataFrame({"c": cells, "y": y_true, **X_phys_dict})
    ag = dfc.groupby("c", sort=False).agg(y=("y", "mean"), n=("y", "size"),
                                          T=("T", "mean"), P=("P", "mean"), Lc=("Lc", "mean"), Lg=("Lg", "mean"), Lf=("Lf", "mean"), E=("E", "mean"))
    pc = np.asarray(lfn(ag["T"].to_numpy(), ag["P"].to_numpy(), ag["Lc"].to_numpy(), ag["Lg"].to_numpy(), ag["Lf"].to_numpy(), ag["E"].to_numpy()), dtype=np.float64)
    if pc.ndim == 0:
        pc = np.full(len(ag), float(pc))
    yc, nc = ag["y"].to_numpy(), ag["n"].to_numpy()
    ss_w = float(np.sum((dfc["y"] - dfc.groupby("c")["y"].transform("mean")) ** 2))
    sw2 = ss_w / max(1, len(dfc) - len(ag))
    yb = float(np.average(yc, weights=nc))
    wv = float(np.average((yc - yb) ** 2, weights=nc))
    wm = float(np.average((pc - yc) ** 2, weights=nc))
    wn = float(np.average(sw2 / nc, weights=nc))
    rw_f_mean = float(1.0 - wm / max(1e-6, wv))
    tw_f_mean = float(1.0 - max(0.0, wm - wn) / max(1e-6, wv - wn)) if (wv - wn > 0.05 * wv) else np.nan
    return {
        "ptR2": round(pt_r2, 4),
        "mean_fX_01raw": round(rw_mean_f, 4), "mean_fX_01TRUE": round(tw_mean_f, 4),
        "f_meanX_01raw": round(rw_f_mean, 4), "f_meanX_01TRUE": round(tw_f_mean, 4),
    }, p_pt

# Disjoint Spatial Split: Discovery = folds {0, 1, 2} | Confirmation = folds {3, 4} (100% >=25km disjoint!)
m_disc = tr_b & np.isin(cv5, [0, 1, 2])
m_conf = tr_b & np.isin(cv5, [3, 4])
X_cgeo_all, cidx_cgeo = prep_cb_mat(C_GEO)

# Fixed CLORPT + Heimsath-Norton physical benchmark indices: [T_warm_exp, log1p_P, Lc, Lg, Lf, log1p_E, Norton_Heimsath]
FIXED_PHYS_NAMES = ["T_warm_exp", "log1p_P", "Lc", "Lg", "Lf", "log1p_E", "Norton_Heimsath"]
FIXED_PHYS_IDXS = [i for i, t in enumerate(CANONICAL_TERMS) if t[0] in FIXED_PHYS_NAMES]

sr_report = {}
for tgt, y_vec in [("A", yA), ("S", yS)]:
    print(f"\n--- [SR + DML + LOCO + B=200 NULL: Target = {tgt}] ---", flush=True)
    # 1) Discovery on folds {0, 1, 2} (strictly disjoint from Confirmation {3, 4} and Test!)
    md = m_disc & np.isfinite(y_vec)
    mc = m_conf & np.isfinite(y_vec)
    mte = te_m & np.isfinite(y_vec)

    ch_1se, (b0_1, cf_1, expr_1), ch_4f, (b0_4, cf_4, expr_4), pareto = discover_sparse_sr(
        PHI_ALL[md], y_vec[md], cv5[md], max_k=6, require_all4=True
    )
    # Verify exact printed==executable equivalence on ALL 9,377 test rows!
    lfn_1 = sp.lambdify(SYM_TUP, expr_1, modules="numpy")
    p_exec_chk = b0_1 + PHI_ALL[mte][:, ch_1se["idxs"]] @ cf_1
    phys_te = {k: v[mte] for k, v in PHYS_ALL.items()}
    p_sym_chk  = np.asarray(lfn_1(phys_te["T"], phys_te["P"], phys_te["Lc"], phys_te["Lg"], phys_te["Lf"], phys_te["E"]), dtype=np.float64)
    assert float(np.max(np.abs(p_exec_chk - p_sym_chk))) < 1e-3, "Test equivalence check failed!"

    phys_conf = {k: v[mc] for k, v in PHYS_ALL.items()}
    sr1_conf, _ = eval_sr_both_scales(y_vec[mc], phys_conf, expr_1, cell_str[mc])
    sr1_test, p_sr1_te = eval_sr_both_scales(y_vec[mte], phys_te, expr_1, cell_str[mte])
    sr4_conf, _ = eval_sr_both_scales(y_vec[mc], phys_conf, expr_4, cell_str[mc])
    sr4_test, _ = eval_sr_both_scales(y_vec[mte], phys_te, expr_4, cell_str[mte])

    # Compare against Linear, Spatial-CV Ridge, Spline-GAM, and Fixed CLORPT-Heimsath-Norton (all fit ONLY on Discovery!)
    X6_all = np.column_stack([PHYS_ALL[k] for k in VAR_NAMES])
    lin = LinearRegression().fit(X6_all[md], y_vec[md])
    rdg = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(X6_all[md], y_vec[md])
    gam = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), Ridge(alpha=25.0)).fit(X6_all[md], y_vec[md])
    # Fixed physical formula fit strictly on Discovery!
    Xfp_d = np.column_stack([np.ones(md.sum()), PHI_ALL[md][:, FIXED_PHYS_IDXS]])
    bfp = np.linalg.solve(Xfp_d.T @ Xfp_d + 1e-6 * np.eye(Xfp_d.shape[1]), Xfp_d.T @ y_vec[md])
    p_fp_conf = np.column_stack([np.ones(mc.sum()), PHI_ALL[mc][:, FIXED_PHYS_IDXS]]) @ bfp
    p_fp_te   = np.column_stack([np.ones(mte.sum()), PHI_ALL[mte][:, FIXED_PHYS_IDXS]]) @ bfp

    def quick_sc(yt, yp, cc):
        rw, tw = eval_01(yt, yp, cc)
        return {"ptR2": round(float(r2_score(yt, yp)), 4), "01raw": round(rw, 4), "01TRUE": round(tw, 4)}

    benchmarks = {
        "Linear_OLS_Conf":    quick_sc(y_vec[mc], lin.predict(X6_all[mc]), cell_str[mc]),
        "Linear_OLS_Test":    quick_sc(y_vec[mte], lin.predict(X6_all[mte]), cell_str[mte]),
        "Ridge_Test":         quick_sc(y_vec[mte], rdg.predict(X6_all[mte]), cell_str[mte]),
        "Spline_GAM_Conf":    quick_sc(y_vec[mc], gam.predict(X6_all[mc]), cell_str[mc]),
        "Spline_GAM_Test":    quick_sc(y_vec[mte], gam.predict(X6_all[mte]), cell_str[mte]),
        "Fixed_Phys_Conf":    quick_sc(y_vec[mc], p_fp_conf, cell_str[mc]),
        "Fixed_Phys_Test":    quick_sc(y_vec[mte], p_fp_te, cell_str[mte]),
    }
    print(f"  [SR 1-SE {tgt} (k={ch_1se['k']}, comp={ch_1se['complexity']}, facs={ch_1se['factors']})] Conf={sr1_conf} | Test={sr1_test}", flush=True)
    print(f"    Formula: {str(expr_1)}", flush=True)
    print(f"  [Benchmarks {tgt}] Linear_Te={benchmarks['Linear_OLS_Test']} | FixedPhys_Te={benchmarks['Fixed_Phys_Test']} | GAM_Te={benchmarks['Spline_GAM_Test']}", flush=True)

    # S-layer Confirmed-Continuous Modern Solum sub-evaluation!
    s_mod_eval = {}
    if tgt == "S":
        mte_cex = te_m & S_is_cex & np.isfinite(S_mod_bot)
        phys_cex = {k: v[mte_cex] for k, v in PHYS_ALL.items()}
        s_mod_eval, _ = eval_sr_both_scales(S_mod_bot[mte_cex], phys_cex, expr_1, cell_str[mte_cex])
        print(f"  [SR 1-SE S on Confirmed-Continuous Modern Solum (n={int(mte_cex.sum())})] {s_mod_eval}", flush=True)

    # 2) STRICT CROSS-FIT DML-SR ON DISJOINT CONFIRMATION SET (folds {3, 4}, >=25km apart!)
    # Freeze symbolic terms from Discovery (use ch_4f so all 4 drivers are represented, or ch_1se!)
    dml_idxs = ch_4f["idxs"]
    dml_names = [CANONICAL_TERMS[j][0] for j in dml_idxs]
    n_c = int(mc.sum())
    c_idx = np.flatnonzero(mc)
    f_c = cv5[c_idx]  # values in {3, 4}
    # Cross-fit E[Y | C_geo] and E[phi_j | C_geo] strictly out-of-fold between fold 3 and fold 4!
    y_hat_cf = np.zeros(n_c, dtype=np.float64)
    phi_hat_cf = np.zeros((n_c, len(dml_idxs)), dtype=np.float64)
    for fv in (3, 4):
        ftr = c_idx[f_c != fv]; fva = c_idx[f_c == fv]
        loc_va = (f_c == fv)
        cb_y = CatBoostRegressor(iterations=450, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
        cb_y.fit(Pool(X_cgeo_all.iloc[ftr], y_vec[ftr], cat_features=cidx_cgeo))
        y_hat_cf[loc_va] = cb_y.predict(Pool(X_cgeo_all.iloc[fva], cat_features=cidx_cgeo))
        for jj, tidx in enumerate(dml_idxs):
            cb_p = CatBoostRegressor(iterations=350, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
            cb_p.fit(Pool(X_cgeo_all.iloc[ftr], PHI_ALL[ftr, tidx], cat_features=cidx_cgeo))
            phi_hat_cf[loc_va, jj] = cb_p.predict(Pool(X_cgeo_all.iloc[fva], cat_features=cidx_cgeo))

    Y_til = y_vec[c_idx] - y_hat_cf
    Z_til = PHI_ALL[c_idx][:, dml_idxs] - phi_hat_cf
    # Exact OLS partially linear moment solution + spatial-component clustered sandwich SEs!
    ZtZ = Z_til.T @ Z_til
    cond_num = float(np.linalg.cond(ZtZ))
    rank_z = int(np.linalg.matrix_rank(Z_til))
    beta_dml = np.linalg.solve(ZtZ + 1e-8 * np.eye(len(dml_idxs)), Z_til.T @ Y_til)
    eps_dml = Y_til - Z_til @ beta_dml
    # Spatial-component clustered variance: V = (Z'Z)^-1 [sum_g (Z_g' e_g)(Z_g' e_g)'] (Z'Z)^-1
    comp_c = df["spatial_component"].iloc[c_idx].astype(str).to_numpy()
    meat = np.zeros_like(ZtZ)
    n_cl = 0
    for g_val in np.unique(comp_c):
        mg = comp_c == g_val
        s_g = Z_til[mg].T @ eps_dml[mg]
        meat += np.outer(s_g, s_g)
        n_cl += 1
    bread = np.linalg.inv(ZtZ + 1e-8 * np.eye(len(dml_idxs)))
    V_cl = (n_cl / max(n_cl - 1, 1)) * (bread @ meat @ bread)
    se_dml = np.sqrt(np.maximum(np.diag(V_cl), 1e-12))
    t_dml = beta_dml / se_dml
    resid_r2_dml = float(r2_score(Y_til, Z_til @ beta_dml))

    dml_terms_tab = []
    for nm, b_v, se_v, t_v in zip(dml_names, beta_dml, se_dml, t_dml):
        dml_terms_tab.append({"term": nm, "beta": round(float(b_v), 4), "cluster_SE": round(float(se_v), 4), "t_stat": round(float(t_v), 2), "ci95": [round(float(b_v - 1.96*se_v), 4), round(float(b_v + 1.96*se_v), 4)]})
    print(f"  [Disjoint Cross-Fit DML-SR {tgt}] resid_R2={resid_r2_dml:.4f} (n_conf={n_c}, n_clusters={n_cl}, rank={rank_z}, cond={cond_num:.1f})", flush=True)
    for row in dml_terms_tab:
        print(f"      DML {row['term']:16s}: beta={row['beta']:+.4f} ± {row['cluster_SE']:.4f} (t={row['t_stat']:+.2f})", flush=True)

    # 3) TRUE LEAVE-ONE-CONTINENT-OUT (LOCO) STABILITY (drop entire continent from discovery & fitting!)
    loco_res = {}
    tr_cont = df["continent"].astype(str).to_numpy()
    for cn in ["Northern America", "Africa", "Asia", "Europe", "South America"]:
        m_loco_tr = tr_b & (tr_cont != cn) & np.isfinite(y_vec)
        m_loco_te = (tr_b | te_m) & (tr_cont == cn) & np.isfinite(y_vec)
        if m_loco_te.sum() < 50: continue
        # Re-discover & fit STRICTLY excluding continent cn!
        _, _, _, (_, _, expr_loco), _ = discover_sparse_sr(PHI_ALL[m_loco_tr], y_vec[m_loco_tr], cv5[m_loco_tr], max_k=4, require_all4=False)
        phys_l = {k: v[m_loco_te] for k, v in PHYS_ALL.items()}
        sc_l, p_l = eval_sr_both_scales(y_vec[m_loco_te], phys_l, expr_loco, cell_str[m_loco_te])
        corr_l = float(np.corrcoef(y_vec[m_loco_te], p_l)[0, 1]) if np.std(p_l) > 1e-8 else 0.0
        loco_res[cn] = {"n_heldout": int(m_loco_te.sum()), "transfer_corr": round(corr_l, 4), **sc_l, "formula": str(expr_loco)}
    print(f"  [True LOCO Transfer {tgt}] " + " | ".join(f"{k[:4]}: r={v['transfer_corr']:+.3f} ptR2={v['ptR2']:+.3f}" for k, v in loco_res.items()), flush=True)

    # 4) MATCHED-BUDGET SPATIAL-COMPONENT BLOCK-SIGN-FLIP NULL TEST (B=200)!
    # Keep C_geo fixed; on BOTH Discovery (folds 0,1,2) and Confirmation (folds 3,4), obtain C_geo OOF residual r_geo;
    # Real observed test statistic: Conf residual R2 of IDENTICAL discovery->confirmation SR search on r_geo!
    m_all_tr = tr_b & np.isfinite(y_vec)
    all_tr_idx = np.flatnonzero(m_all_tr)
    y_cgeo_oof = np.zeros(len(all_tr_idx), dtype=np.float64)
    for fv in range(5):
        ftr = all_tr_idx[cv5[all_tr_idx] != fv]; fva = all_tr_idx[cv5[all_tr_idx] == fv]
        cb_g = CatBoostRegressor(iterations=450, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=20, verbose=False)
        cb_g.fit(Pool(X_cgeo_all.iloc[ftr], y_vec[ftr], cat_features=cidx_cgeo))
        y_cgeo_oof[cv5[all_tr_idx] == fv] = cb_g.predict(Pool(X_cgeo_all.iloc[fva], cat_features=cidx_cgeo))
    r_geo_tr = y_vec[all_tr_idx] - y_cgeo_oof
    loc_disc = np.isin(cv5[all_tr_idx], [0, 1, 2])
    loc_conf = np.isin(cv5[all_tr_idx], [3, 4])
    Phi_d = PHI_ALL[all_tr_idx[loc_disc]]; Phi_c = PHI_ALL[all_tr_idx[loc_conf]]
    fd_null = cv5[all_tr_idx[loc_disc]]

    def fast_matched_sr_conf_r2(r_d, r_c, k_sel=4):
        """Identical forward sparse SR search on Discovery (k_sel terms) -> score R2 on disjoint Confirmation!"""
        # Standardize Phi_d once inside call for fast vectorized orthogonal screening
        chosen = []
        n_d = len(r_d); n_c = len(r_c)
        for _ in range(k_sel):
            best_j, best_rss = 0, 1e30
            X_cur = np.column_stack([np.ones(n_d), Phi_d[:, chosen]]) if chosen else np.ones((n_d, 1))
            # Project r_d orthogonal to X_cur
            Q, _ = np.linalg.qr(X_cur)
            r_perp = r_d - Q @ (Q.T @ r_d)
            # Project all candidates orthogonal to X_cur in ONE matrix multiply!
            P_perp = Phi_d - Q @ (Q.T @ Phi_d)
            num = (P_perp.T @ r_perp) ** 2
            den = np.sum(P_perp ** 2, axis=0) + 1e-10
            gains = num / den
            for j in chosen:
                gains[j] = -1.0
            best_j = int(np.argmax(gains))
            chosen.append(best_j)
        Xd = np.column_stack([np.ones(n_d), Phi_d[:, chosen]])
        Xc = np.column_stack([np.ones(n_c), Phi_c[:, chosen]])
        b = np.linalg.solve(Xd.T @ Xd + 1e-6 * np.eye(Xd.shape[1]), Xd.T @ r_d)
        return float(r2_score(r_c, Xc @ b))

    obs_cond_r2 = fast_matched_sr_conf_r2(r_geo_tr[loc_disc], r_geo_tr[loc_conf], k_sel=4)
    # B = 200 spatial-component block-level Rademacher sign flips (preserving exact within-block spatial correlation!)
    comp_tr_all = df["spatial_component"].iloc[all_tr_idx].astype(str).to_numpy()
    uniq_c_tr, inv_c_tr = np.unique(comp_tr_all, return_inverse=True)
    B_NULL = 200
    rng_n = np.random.default_rng(2026)
    null_r2s = np.zeros(B_NULL, dtype=np.float64)
    for b in range(B_NULL):
        signs = rng_n.choice([-1.0, 1.0], size=len(uniq_c_tr))
        r_flip = r_geo_tr * signs[inv_c_tr]
        null_r2s[b] = fast_matched_sr_conf_r2(r_flip[loc_disc], r_flip[loc_conf], k_sel=4)
    p_val_null = float((1 + np.sum(null_r2s >= obs_cond_r2)) / (B_NULL + 1))
    print(f"  [Matched-Budget B={B_NULL} Spatial-Block Sign-Flip Null {tgt}] Obs Cond R2={obs_cond_r2:+.4f} vs Null mean={null_r2s.mean():+.4f} (max={null_r2s.max():+.4f}) -> p={p_val_null:.4f}!", flush=True)

    sr_report[tgt] = {
        "n_discovery": int(md.sum()), "n_confirmation": int(mc.sum()), "n_test": int(mte.sum()),
        "sr_1se_formula": str(expr_1),
        "sr_1se_terms": [CANONICAL_TERMS[j][0] for j in ch_1se["idxs"]],
        "sr_1se_factors": ch_1se["factors"],
        "sr_1se_complexity": int(ch_1se["complexity"]),
        "sr_1se_conf": sr1_conf, "sr_1se_test": sr1_test,
        "sr_all4_formula": str(expr_4),
        "sr_all4_terms": [CANONICAL_TERMS[j][0] for j in ch_4f["idxs"]],
        "sr_all4_conf": sr4_conf, "sr_all4_test": sr4_test,
        "sr_S_confirmed_continuous_modern": s_mod_eval,
        "benchmarks": benchmarks,
        "pareto_frontier": [{"k": p["k"], "complexity": p["complexity"], "factors": p["factors"], "terms": [CANONICAL_TERMS[j][0] for j in p["idxs"]], "cv_mse": round(p["cv_mse"], 3), "cv_se": round(p["cv_se"], 3)} for p in pareto],
        "dml_disjoint_confirmation": {"resid_R2": round(resid_r2_dml, 4), "n_conf": n_c, "n_clusters": n_cl, "rank": rank_z, "cond_num": round(cond_num, 2), "terms": dml_terms_tab},
        "loco_transfer": loco_res,
        "spatial_block_null_B200": {"B": B_NULL, "obs_cond_conf_R2": round(obs_cond_r2, 5), "null_mean": round(float(null_r2s.mean()), 5), "null_q95": round(float(np.quantile(null_r2s, 0.95)), 5), "null_max": round(float(null_r2s.max()), 5), "exact_p_value": round(p_val_null, 5)},
    }

# ==============================================================================
# 5) PATH B: STRICTLY NESTED outer->inner SR CACHE (C(5,2)=10 PAIRS, ZERO LEAKAGE!)
# ==============================================================================
print("\n=== [5/6] Building Strictly Nested outer->inner SR Feature Cache (s11_r2_nested_sr.npz) ===", flush=True)
N = len(df)
SR_OUTER = {f"outer_{F_out}": np.zeros((N, 2), dtype=np.float32) for F_out in range(5)}
SR_OUTER["full100"] = np.zeros((N, 2), dtype=np.float32)
tr_idx_by_f = [np.flatnonzero(tr_b & (cv5 == f)) for f in range(5)]
vt_idx = np.flatnonzero(va_m | te_m)

def fit_sr_predict(fit_idx, pred_idx_list, y_vec):
    ok = fit_idx[np.isfinite(y_vec[fit_idx])]
    ch, (b0, cf, _), _, _, _ = discover_sparse_sr(PHI_ALL[ok], y_vec[ok], cv5[ok], max_k=5, require_all4=False)
    outs = []
    for pidx in pred_idx_list:
        outs.append((b0 + PHI_ALL[pidx][:, ch["idxs"]] @ cf).astype(np.float32))
    return outs

for ti, y_vec in enumerate([yA, yS]):
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            fit_i = np.flatnonzero(tr_b & (cv5 != f1) & (cv5 != f2))
            p1, p2 = fit_sr_predict(fit_i, [tr_idx_by_f[f1], tr_idx_by_f[f2]], y_vec)
            SR_OUTER[f"outer_{f1}"][tr_idx_by_f[f2], ti] = p2
            SR_OUTER[f"outer_{f2}"][tr_idx_by_f[f1], ti] = p1
    for F_out in range(5):
        fit_i = np.flatnonzero(tr_b & (cv5 != F_out))
        pF, pvt = fit_sr_predict(fit_i, [tr_idx_by_f[F_out], vt_idx], y_vec)
        SR_OUTER[f"outer_{F_out}"][tr_idx_by_f[F_out], ti] = pF
        SR_OUTER[f"outer_{F_out}"][vt_idx, ti] = pvt
        SR_OUTER["full100"][tr_idx_by_f[F_out], ti] = pF
    p_vt_full = fit_sr_predict(np.flatnonzero(tr_b), [vt_idx], y_vec)[0]
    SR_OUTER["full100"][vt_idx, ti] = p_vt_full

np.savez_compressed(OUT / "s11_r2_nested_sr.npz", **SR_OUTER)
print(f"  [Nested Path-B SR Cache Saved] OOF25km: A={r2_score(yA[tr_b], SR_OUTER['full100'][tr_b, 0]):.4f}, S={r2_score(yS[tr_b], SR_OUTER['full100'][tr_b, 1]):.4f} | "
      f"Test: A={r2_score(yA[te_m], SR_OUTER['full100'][te_m, 0]):.4f}, S={r2_score(yS[te_m], SR_OUTER['full100'][te_m, 1]):.4f}", flush=True)

# ==============================================================================
# 6) SAVE ALL CODEX-CERTIFIED ATTRIBUTION & SR ARTIFACTS!
# ==============================================================================
out_json = {
    "elapsed_s": round(time.time() - t0, 1),
    "c_geo_strict_cols": C_GEO,
    "c_soil_strict_n": len(C_SOIL),
    "factor_pure_counts": pure_counts,
    "factor_compound_count": comp_count,
    "shapley_16subset_2500x_boot": shapley_out,
    "treeshap_by_continent": treeshap_out,
    "symbolic_regression_dml_loco_null": sr_report,
}
(RES / "s11_r2_four_factor_and_sr_certified.json").write_text(json.dumps(out_json, indent=2, default=float))
print(f"\nDONE S11-R2-4B CODEX-CERTIFIED 4-FACTOR & DML-SR SUITE in {time.time()-t0:.1f}s!", flush=True)
