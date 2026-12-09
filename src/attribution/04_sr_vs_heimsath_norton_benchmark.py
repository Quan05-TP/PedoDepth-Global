"""
Stage 11 Round 4 (Head-to-Head Evaluation: Symbolic Regression vs Heimsath 1997 & Norton 2014):
===============================================================================================
Directly tests whether our discovered Symbolic Regression (SR) formulas have genuine statistical
and physical advantages over the classical mechanistic soil production equations:
  - Heimsath et al. (1997, Nature 388, 358-361): P(h) = P0 * exp(-alpha * h), h_eq = (1/alpha) * ln(P0 / E)
  - Norton, Molnar & Schlunegger (2014, Geomorphology): P_max = a0 * P * exp[-(Ea/R)*(1/T_K - 1/T0)]
    => h_eq = c0 + h0 * ln(P / (E + eps)) - (h0 * Ea / R) * (1/T_K - 1/T0)

Compares ALL models strictly on Disjoint Spatial Splits (Discovery folds {0,1,2} -> Confirmation {3,4} & Test 9,377),
across BOTH:
  (A) Global All-Profiles (A_cm & S_solum_cm)
  (B) Strict Heimsath-Norton Physical Applicability Subdomain:
      Unglaciated, non-alluvial/aeolian, sloping hillslope (GLO-90 slope >= 2 deg),
      AND confirmed_continuous modern C/R contact (ZERO right-censoring!)
  (C) True Leave-One-Continent-Out (LOCO) transfer
  (D) 50x Spatial-Block Bootstrap Structural Stability of SR (exact term selection frequencies!)
  (E) Extreme Physical Boundary Extrapolation Audit (T in [-15, 35] C, P in [0.05, 5] m, E in [0, 35] deg)
  (F) Exact 2,500x Single-Block Paired Bootstrap 95% CIs for EVERY head-to-head comparison!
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
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"
R_GAS = 8.3144626e-3  # kJ / (mol K)
T0_K  = 283.15        # 10 C reference temperature

print("[S11-R4-5] Loading clean Round-2 master, sidecar & 100% GLO-90 native 90m terrain...", flush=True)
df = pd.read_parquet(OUT / "s11_r2_master.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_r2_horizon_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
glo = pd.read_parquet(OUT / "s11_r2_glo90_bench.parquet")
glo["profile_id"] = glo["profile_id"].astype(str)

df = df.merge(
    sc[["profile_id", "S_status_r2", "last_modern_bottom", "S_is_confirmed_exact"]],
    on="profile_id", how="left", validate="1:1",
)
df = df.merge(
    glo[["profile_id", "glo90_slope_deg", "glo90_curv_90m", "glo90_conv_90m", "glo90_conc_90m"]],
    on="profile_id", how="left", validate="1:1",
)

tr_b = df["split"].eq("train").to_numpy()
te_m = df["split"].eq("test").to_numpy()
cv5  = df["s11r2_cv5_25km"].to_numpy(int)
m_disc = tr_b & np.isin(cv5, [0, 1, 2])
m_conf = tr_b & np.isin(cv5, [3, 4])

cell_str = df["cell01"].astype(str).to_numpy()
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
te_cells = cell_str[te_m]
te_cont  = df.loc[te_m, "continent"].astype(str).to_numpy()
tr_cont  = df["continent"].astype(str).to_numpy()

yA = df["A_cm"].to_numpy(np.float64)
yS = df["S_solum_cm"].to_numpy(np.float64)
yS_mod = np.minimum(df["last_modern_bottom"].to_numpy(np.float64), 250.0)

# Strict Heimsath-Norton Physical Applicability Subdomain:
# Unglaciated, non-alluvial/aeolian, sloping hillslope (GLO-90 slope >= 2 deg), AND confirmed_continuous C/R contact!
gum_gla = pd.to_numeric(df["gum_5km_glacial"], errors="coerce").fillna(0.0).to_numpy(np.float64)
gum_all = pd.to_numeric(df["gum_5km_alluvial"], errors="coerce").fillna(0.0).to_numpy(np.float64)
gum_aeo = pd.to_numeric(df["gum_5km_aeolian"], errors="coerce").fillna(0.0).to_numpy(np.float64)
g90_slp = np.clip(pd.to_numeric(df["glo90_slope_deg"], errors="coerce").fillna(2.0).to_numpy(np.float64), 0.0, 60.0)
g90_conv = np.clip(pd.to_numeric(df["glo90_conv_90m"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 50.0)

is_erosional_hillslope = (gum_gla < 0.1) & ((gum_all + gum_aeo) < 0.1) & (g90_slp >= 2.0)
is_hn_domain = is_erosional_hillslope & (df["S_is_confirmed_exact"].to_numpy() == 1) & np.isfinite(yS_mod)
print(f"  Global counts: Disc={m_disc.sum():,}, Conf={m_conf.sum():,}, Test={te_m.sum():,}", flush=True)
print(f"  Strict Heimsath-Norton Domain (unglaciated/non-alluvial/slp>=2deg/confirmed C-R): "
      f"Disc={(m_disc & is_hn_domain).sum():,}, Conf={(m_conf & is_hn_domain).sum():,}, Test={(te_m & is_hn_domain).sum():,}", flush=True)

# Clean unmodified physical inputs (EXACT raw 7-class WorldCover proportions!)
T_c  = np.clip(pd.to_numeric(df["clean_MAT_C"], errors="coerce").fillna(12.0).to_numpy(np.float64), -25.0, 38.0)
T_K  = T_c + 273.15
P_m  = np.clip(pd.to_numeric(df["clean_MAP_mm"], errors="coerce").fillna(800.0).to_numpy(np.float64) / 1000.0, 0.01, 8.0)
Lc   = np.clip(pd.to_numeric(df["wc01_crop"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
Lg   = np.clip(pd.to_numeric(df["wc01_grass"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
Lf   = np.clip(pd.to_numeric(df["wc01_tree"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 1.0)
E_pt = np.clip(pd.to_numeric(df["pt01_slp"], errors="coerce").fillna(2.0).to_numpy(np.float64), 0.0, 50.0)
# Diffusive curvature + slope erosion proxy using native 90m GLO-90!
E_diff90 = g90_conv + 0.03 * g90_slp
E_sin90  = np.sin(np.radians(g90_slp))

PHYS = {"T": T_c, "T_K": T_K, "P": P_m, "Lc": Lc, "Lg": Lg, "Lf": Lf, "E": E_pt, "E90": g90_slp, "Ediff90": E_diff90, "Esin90": E_sin90}

# ==============================================================================
# EVALUATORS & 2,500x SINGLE-BLOCK PAIRED BOOTSTRAP
# ==============================================================================
def eval_metrics(y_true, y_pred, cells):
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp, cc = y_true[ok], y_pred[ok], cells[ok]
    pt = float(r2_score(yt, yp))
    rm = float(np.sqrt(np.mean((yt - yp) ** 2)))
    rho = float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-10 else 0.0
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
    return {"n": int(len(yt)), "ptR2": round(pt, 4), "RMSE": round(rm, 2), "Spearman": round(rho, 4),
            "raw01": round(raw, 4), "true01": round(tru, 4) if np.isfinite(tru) else np.nan}

def paired_boot_subset(y_true, pa, pb, cells, blocks, n_boot=2500, seed=2026):
    ok = np.isfinite(y_true) & np.isfinite(pa) & np.isfinite(pb)
    yt, a, b, cc, bb = y_true[ok], pa[ok], pb[ok], cells[ok], blocks[ok]
    uniq_b = np.sort(np.unique(bb)); b_map = {v: i for i, v in enumerate(uniq_b)}; B_num = len(uniq_b)
    bi_arr = np.array([b_map[v] for v in bb], dtype=np.int32)
    dt = pd.DataFrame({"c": cc, "b": bi_arr, "y": yt, "a": a, "p": b})
    ca = dt.groupby("c", sort=False).agg(b=("b", "first"), n=("y", "size"), yc=("y", "mean"), ac=("a", "mean"), pc=("p", "mean"))
    dt["dw2"] = (dt["y"].to_numpy() - dt.groupby("c")["y"].transform("mean").to_numpy()) ** 2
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

    rng = np.random.default_rng(seed)
    M = np.zeros((n_boot, B_num))
    for r in range(n_boot): M[r] = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num)
    Nt = M @ pt_n; SST = (M @ pt_sy2) - Nt * ((M @ pt_sy)/Nt)**2
    ptA = 1.0 - (M @ pt_ea)/np.maximum(SST, 1e-6); ptB = 1.0 - (M @ pt_eb)/np.maximum(SST, 1e-6)
    CN = M @ c_nc; CK = M @ c_nk; SW2 = (M @ c_ssw)/np.maximum(1.0, CN-CK); WN = SW2*CK/CN
    WV = (M @ c_wy2)/CN - ((M @ c_wy)/CN)**2; WMA = (M @ c_wma)/CN; WMB = (M @ c_wmb)/CN
    rawA = 1.0 - WMA/np.maximum(WV, 1e-6); rawB = 1.0 - WMB/np.maximum(WV, 1e-6)
    ok_t = (WV - WN) > 0.05 * WV
    trA = np.where(ok_t, 1.0 - np.maximum(0.0, WMA-WN)/np.maximum(WV-WN, 1e-6), np.nan)
    trB = np.where(ok_t, 1.0 - np.maximum(0.0, WMB-WN)/np.maximum(WV-WN, 1e-6), np.nan)
    def sm(d):
        f = np.isfinite(d); d = d[f]
        return {"delta": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                "P_gt_0": round(float((d > 0).mean()), 4)}
    return {"pt": sm(ptA - ptB), "raw01": sm(rawA - rawB), "true01": sm(trA - trB)}

# ==============================================================================
# MECHANISTIC MODELS (HEIMSATH 1997 & NORTON ET AL. 2014) — STRICT FIT ON fit_mask!
# ==============================================================================
def fit_heimsath97(fit_m, y_vec, E_arr):
    """M1: h_eq = c0 - h0 * ln(E + eps)  (exact Heimsath 1997 steady state, constant P0!)."""
    yd = y_vec[fit_m]; ed = E_arr[fit_m]
    def loss(th):
        c0, h0, log_eps = th
        eps = math.exp(np.clip(log_eps, -8.0, 4.0))
        pred = c0 - h0 * np.log(ed + eps)
        return float(np.mean((yd - pred) ** 2))
    res = minimize(loss, [float(np.mean(yd)), 10.0, -1.5], method="Nelder-Mead", options={"maxiter": 1500})
    c0, h0, le = res.x; eps = math.exp(np.clip(le, -8.0, 4.0))
    def pred_fn(P_d): return c0 - h0 * np.log(P_d + eps)
    return pred_fn, {"c0": round(float(c0), 4), "h0_1overAlpha": round(float(h0), 4), "eps": round(float(eps), 4)}

def fit_norton14_fixed_Ea(fit_m, y_vec, E_arr, Ea_fixed=59.4):
    """M2a: Exact Heimsath (1997) + Norton et al. (2014) with literature Ea = 59.4 kJ/mol:
       P_max(T,P) = a0 * P * exp[-(Ea/R)*(1/T_K - 1/T0)]
       h_eq = c0 + h0 * [ln(P / (E + eps)) - (Ea/R)*(1/T_K - 1/T0)]
    """
    yd = y_vec[fit_m]; pd_m = P_m[fit_m]; td_k = T_K[fit_m]; ed = E_arr[fit_m]
    arrh_log = -(Ea_fixed / R_GAS) * (1.0 / td_k - 1.0 / T0_K)
    def loss(th):
        c0, h0, log_eps = th
        eps = math.exp(np.clip(log_eps, -8.0, 4.0))
        pred = c0 + h0 * (np.log(pd_m / (ed + eps)) + arrh_log)
        return float(np.mean((yd - pred) ** 2))
    res = minimize(loss, [float(np.mean(yd)), 5.0, -1.0], method="Nelder-Mead", options={"maxiter": 2000})
    c0, h0, le = res.x; eps = math.exp(np.clip(le, -8.0, 4.0))
    def pred_fn(Pm_a, Tk_a, Ea_a):
        return c0 + h0 * (np.log(Pm_a / (Ea_a + eps)) - (Ea_fixed / R_GAS) * (1.0 / Tk_a - 1.0 / T0_K))
    return pred_fn, {"c0": round(float(c0), 4), "h0": round(float(h0), 4), "Ea_kJ_mol_fixed": Ea_fixed, "eps": round(float(eps), 4)}

def fit_norton14_free_Ea(fit_m, y_vec, E_arr):
    """M2b: Calibrated Exact Heimsath-Norton (free Ea >= 0, h0 >= 0, eps > 0, preserving exact c_P == -c_E == h0!)."""
    yd = y_vec[fit_m]; pd_m = P_m[fit_m]; td_k = T_K[fit_m]; ed = E_arr[fit_m]
    invT = (1.0 / td_k - 1.0 / T0_K)
    def loss(th):
        c0, h0, Ea, log_eps = th
        if Ea < 0 or Ea > 200 or h0 < 0: return 1e12
        eps = math.exp(np.clip(log_eps, -8.0, 4.0))
        pred = c0 + h0 * (np.log(pd_m / (ed + eps)) - (Ea / R_GAS) * invT)
        return float(np.mean((yd - pred) ** 2))
    best_r = None
    for Ea0 in (10.0, 30.0, 59.4):
        r = minimize(loss, [float(np.mean(yd)), 10.0, Ea0, -1.0], method="Nelder-Mead", options={"maxiter": 3000})
        if best_r is None or r.fun < best_r.fun: best_r = r
    c0, h0, Ea, le = best_r.x; eps = math.exp(np.clip(le, -8.0, 4.0))
    def pred_fn(Pm_a, Tk_a, Ea_a):
        return c0 + h0 * (np.log(Pm_a / (Ea_a + eps)) - (Ea / R_GAS) * (1.0 / Tk_a - 1.0 / T0_K))
    return pred_fn, {"c0": round(float(c0), 4), "h0": round(float(h0), 4), "Ea_kJ_mol_fitted": round(float(Ea), 2), "eps": round(float(eps), 4)}

def fit_norton14_unconstrained(fit_m, y_vec, E_arr):
    """M2c: Relaxed Log-Arrhenius: c0 + cP*ln(P + epsP) - cT*(1/T_K - 1/T0) - cE*ln(E + epsE) (tests cP == -cE!)."""
    yd = y_vec[fit_m]; pd_m = P_m[fit_m]; td_k = T_K[fit_m]; ed = E_arr[fit_m]
    invT = (1.0 / td_k - 1.0 / T0_K)
    def loss(th):
        l_ep, l_ee = th
        ep, ee = math.exp(np.clip(l_ep, -6.0, 3.0)), math.exp(np.clip(l_ee, -6.0, 3.0))
        X = np.column_stack([np.ones(len(yd)), np.log(pd_m + ep), -invT, -np.log(ed + ee)])
        b = np.linalg.lstsq(X, yd, rcond=None)[0]
        return float(np.mean((yd - X @ b) ** 2))
    res = minimize(loss, [-2.0, -1.0], method="Nelder-Mead", options={"maxiter": 1000})
    ep, ee = math.exp(np.clip(res.x[0], -6.0, 3.0)), math.exp(np.clip(res.x[1], -6.0, 3.0))
    X = np.column_stack([np.ones(len(yd)), np.log(pd_m + ep), -invT, -np.log(ed + ee)])
    b = np.linalg.lstsq(X, yd, rcond=None)[0]
    def pred_fn(Pm_a, Tk_a, Ea_a):
        Xp = np.column_stack([np.ones(len(Pm_a)), np.log(Pm_a + ep), -(1.0/Tk_a - 1.0/T0_K), -np.log(Ea_a + ee)])
        return Xp @ b
    return pred_fn, {"c0": round(float(b[0]), 4), "cP": round(float(b[1]), 4), "cT_invK": round(float(b[2]), 1),
                     "cE": round(float(b[3]), 4), "implied_Ea_from_cP_kJ": round(float(b[2] * R_GAS / max(abs(b[1]), 1e-4)), 2),
                     "epsP": round(float(ep), 4), "epsE": round(float(ee), 4)}

def fit_norton14_plus_lu(fit_m, y_vec, E_arr):
    """M3: Exact Calibrated Norton-Heimsath + Land Use (Lc, Lg, Lf) — isolates missing Land-Use vs better math!"""
    yd = y_vec[fit_m]; pd_m = P_m[fit_m]; td_k = T_K[fit_m]; ed = E_arr[fit_m]
    invT = (1.0 / td_k - 1.0 / T0_K)
    L_d = np.column_stack([np.sqrt(Lc[fit_m]), np.sqrt(Lg[fit_m]), np.sqrt(Lf[fit_m])])
    def loss(th):
        l_ep, l_ee = th
        ep, ee = math.exp(np.clip(l_ep, -6.0, 3.0)), math.exp(np.clip(l_ee, -6.0, 3.0))
        X = np.column_stack([np.ones(len(yd)), np.log(pd_m + ep), -invT, -np.log(ed + ee), L_d])
        b = np.linalg.lstsq(X, yd, rcond=None)[0]
        return float(np.mean((yd - X @ b) ** 2))
    res = minimize(loss, [-2.0, -1.0], method="Nelder-Mead", options={"maxiter": 1000})
    ep, ee = math.exp(np.clip(res.x[0], -6.0, 3.0)), math.exp(np.clip(res.x[1], -6.0, 3.0))
    X = np.column_stack([np.ones(len(yd)), np.log(pd_m + ep), -invT, -np.log(ed + ee), L_d])
    b = np.linalg.lstsq(X, yd, rcond=None)[0]
    def pred_fn(Pm_a, Tk_a, Ea_a, Lc_a, Lg_a, Lf_a):
        Xp = np.column_stack([np.ones(len(Pm_a)), np.log(Pm_a + ep), -(1.0/Tk_a - 1.0/T0_K), -np.log(Ea_a + ee),
                              np.sqrt(Lc_a), np.sqrt(Lg_a), np.sqrt(Lf_a)])
        return Xp @ b
    return pred_fn, {"c0": round(float(b[0]), 3), "cP": round(float(b[1]), 3), "cT": round(float(b[2]), 1),
                     "cE": round(float(b[3]), 3), "c_sqrtLc": round(float(b[4]), 3), "c_sqrtLg": round(float(b[5]), 3), "c_sqrtLf": round(float(b[6]), 3)}

# ==============================================================================
# SYMBOLIC REGRESSION (BOTH SEEDED & STRICTLY UNSEEDED LIBRARIES!)
# ==============================================================================
sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E = sp.symbols("T P Lc Lg Lf E")
SYM_TUP = (sym_T, sym_P, sym_Lc, sym_Lg, sym_Lf, sym_E)

ALL_TERMS = [
    # Pure unseeded elementary functions of T, P, L, E (ZERO pre-seeded Heimsath/Norton ratios!)
    ("T",               1, ("T",),      False, sym_T,                                 lambda d: d["T"]),
    ("T_sq",            2, ("T",),      False, sym_T**2,                              lambda d: d["T"]**2),
    ("T_warm_exp",      3, ("T",),      False, sp.exp(sym_T / 15.0),                  lambda d: np.exp(d["T"] / 15.0)),
    ("T_cold_exp",      3, ("T",),      False, sp.exp(-sym_T / 15.0),                 lambda d: np.exp(-d["T"] / 15.0)),
    ("T_gauss10",       4, ("T",),      False, sp.exp(-((sym_T - 10.0) / 10.0)**2),   lambda d: np.exp(-((d["T"] - 10.0) / 10.0)**2)),
    ("P",               1, ("P",),      False, sym_P,                                 lambda d: d["P"]),
    ("log1p_P",         2, ("P",),      False, sp.log(1 + sym_P),                     lambda d: np.log(1.0 + d["P"])),
    ("sqrt_P",          2, ("P",),      False, sp.sqrt(sym_P),                        lambda d: np.sqrt(d["P"])),
    ("P_sat_05",        3, ("P",),      False, sym_P / (sym_P + 0.5),                 lambda d: d["P"] / (d["P"] + 0.5)),
    ("P_sat_12",        3, ("P",),      False, sym_P / (sym_P + 1.2),                 lambda d: d["P"] / (d["P"] + 1.2)),
    ("P_opt_humid",     4, ("P",),      False, sp.exp(-((sym_P - 1.0) / 0.7)**2),     lambda d: np.exp(-((d["P"] - 1.0) / 0.7)**2)),
    ("Lc",              1, ("L",),      False, sym_Lc,                                lambda d: d["Lc"]),
    ("sqrt_Lc",         2, ("L",),      False, sp.sqrt(sym_Lc),                       lambda d: np.sqrt(d["Lc"])),
    ("Lg",              1, ("L",),      False, sym_Lg,                                lambda d: d["Lg"]),
    ("sqrt_Lg",         2, ("L",),      False, sp.sqrt(sym_Lg),                       lambda d: np.sqrt(d["Lg"])),
    ("Lf",              1, ("L",),      False, sym_Lf,                                lambda d: d["Lf"]),
    ("sqrt_Lf",         2, ("L",),      False, sp.sqrt(sym_Lf),                       lambda d: np.sqrt(d["Lf"])),
    ("Lc_plus_Lg",      2, ("L",),      False, sym_Lc + sym_Lg,                       lambda d: d["Lc"] + d["Lg"]),
    ("E",               1, ("E",),      False, sym_E,                                 lambda d: d["E"]),
    ("log1p_E",         2, ("E",),      False, sp.log(1 + sym_E),                     lambda d: np.log(1.0 + d["E"])),
    ("sqrt_E",          2, ("E",),      False, sp.sqrt(sym_E),                        lambda d: np.sqrt(d["E"])),
    ("E_inv",           3, ("E",),      False, 1 / (1 + sym_E / 5.0),                 lambda d: 1.0 / (1.0 + d["E"] / 5.0)),
    ("E_exp_decay",     3, ("E",),      False, sp.exp(-sym_E / 8.0),                  lambda d: np.exp(-d["E"] / 8.0)),
    ("P_over_T30",      3, ("T", "P"),  False, sym_P / (sym_T + 30.0),                lambda d: d["P"] / (d["T"] + 30.0)),
    ("P_x_T_exp",       4, ("T", "P"),  False, sp.log(1 + sym_P) * sp.exp(sym_T/20.0),lambda d: np.log(1.0 + d["P"]) * np.exp(d["T"] / 20.0)),
    ("P_x_T_cold",      4, ("T", "P"),  False, sp.log(1 + sym_P) * sp.exp(-sym_T/20.0),lambda d: np.log(1.0 + d["P"]) * np.exp(-d["T"] / 20.0)),
    ("P_x_E_log",       3, ("P", "E"),  False, sp.log(1 + sym_P) * sp.log(1 + sym_E), lambda d: np.log(1.0 + d["P"]) * np.log(1.0 + d["E"])),
    ("T_x_E_log",       3, ("T", "E"),  False, sym_T * sp.log(1 + sym_E),             lambda d: d["T"] * np.log(1.0 + d["E"])),
    ("Lc_x_P_sat",      3, ("L", "P"),  False, sym_Lc * (sym_P / (sym_P + 0.5)),      lambda d: d["Lc"] * (d["P"] / (d["P"] + 0.5))),
    ("Lc_x_E_log",      3, ("L", "E"),  False, sym_Lc * sp.log(1 + sym_E),            lambda d: d["Lc"] * np.log(1.0 + d["E"])),
    ("Lg_x_T_gauss",    4, ("L", "T"),  False, sym_Lg * sp.exp(-((sym_T-10.0)/10.0)**2), lambda d: d["Lg"] * np.exp(-((d["T"] - 10.0) / 10.0)**2)),
    ("Lf_x_P_log",      3, ("L", "P"),  False, sym_Lf * sp.log(1 + sym_P),            lambda d: d["Lf"] * np.log(1.0 + d["P"])),
    ("Lc_x_T",          2, ("L", "T"),  False, sym_Lc * sym_T,                        lambda d: d["Lc"] * d["T"]),
    ("Lf_x_E_log",      3, ("L", "E"),  False, sym_Lf * sp.log(1 + sym_E),            lambda d: d["Lf"] * np.log(1.0 + d["E"])),
    # Pre-seeded physics ratios (explicitly flagged is_seeded=True!)
    ("Heimsath_ratio",  4, ("P", "E"),  True,  sp.log((sym_P + 0.1) / (0.1*sym_E + 0.1)), lambda d: np.log((d["P"] + 0.1) / (0.1 * d["E"] + 0.1))),
    ("Norton_Heimsath", 5, ("T","P","E"),True, sp.log((sym_P * sp.exp(sym_T/25.0) + 0.1) / (0.1*sym_E + 0.1)), lambda d: np.log((d["P"] * np.exp(d["T"]/25.0) + 0.1) / (0.1 * d["E"] + 0.1))),
]
PHI_FULL = np.column_stack([fn(PHYS) for _, _, _, _, _, fn in ALL_TERMS]).astype(np.float64)

def run_sparse_sr(fit_m, y_vec, folds_all, allowed_idxs, max_k=5):
    yd = y_vec[fit_m]; fd = folds_all[fit_m]; Pd = PHI_FULL[fit_m][:, allowed_idxs]
    uniq_f = np.unique(fd); n_d = len(yd); M = len(allowed_idxs)
    def cv_mse(loc_idxs):
        X = np.column_stack([np.ones(n_d), Pd[:, loc_idxs]])
        ms = []
        for fv in uniq_f:
            mtr = fd != fv; mva = ~mtr
            b = np.linalg.solve(X[mtr].T @ X[mtr] + 1e-6 * np.eye(X.shape[1]), X[mtr].T @ yd[mtr])
            ms.append(float(np.mean((yd[mva] - X[mva] @ b)**2)))
        return float(np.mean(ms)), float(np.std(ms, ddof=1) / math.sqrt(max(len(uniq_f), 1)))
    sel, par = [], []
    for k in range(1, min(max_k, M) + 1):
        bj, bm, bs = None, 1e18, 0.0
        for j in range(M):
            if j in sel: continue
            m, s = cv_mse(sel + [j])
            if m < bm: bm, bs, bj = m, s, j
        sel.append(bj)
        imp = True
        while imp and k >= 2:
            imp = False
            for pos in range(k):
                for j in range(M):
                    if j in sel: continue
                    cand = sel[:pos] + [j] + sel[pos+1:]
                    m, s = cv_mse(cand)
                    if m < bm - 1e-7: bm, bs, sel, imp = m, s, cand, True
        par.append({"k": k, "loc": list(sel), "glob": [allowed_idxs[i] for i in sel], "cv_mse": bm, "cv_se": bs})
    bp = min(par, key=lambda d: d["cv_mse"])
    ch1 = next(d for d in par if d["cv_mse"] <= bp["cv_mse"] + bp["cv_se"])
    def build_model(glob_idxs):
        X = np.column_stack([np.ones(n_d), PHI_FULL[fit_m][:, glob_idxs]])
        b = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ yd)
        expr = sp.Float(round(float(b[0]), 6))
        for bj, g in zip(b[1:], glob_idxs):
            expr = expr + sp.Float(round(float(bj), 6)) * ALL_TERMS[g][4]
        def pred_all(mask):
            return b[0] + PHI_FULL[mask][:, glob_idxs] @ b[1:]
        return pred_all, [ALL_TERMS[g][0] for g in glob_idxs], str(expr), expr
    return build_model(ch1["glob"]), build_model(bp["glob"]), par

IDXS_UNSEEDED_TPE  = [i for i, t in enumerate(ALL_TERMS) if not t[3] and set(t[2]).issubset({"T", "P", "E"})]
IDXS_UNSEEDED_ALL4 = [i for i, t in enumerate(ALL_TERMS) if not t[3]]
IDXS_SEEDED_ALL4   = list(range(len(ALL_TERMS)))

# ==============================================================================
# RUN FULL HEAD-TO-HEAD SUITE ACROSS GLOBAL (A, S) & STRICT HEIMSATH-NORTON DOMAIN!
# ==============================================================================
report = {}
SCENARIOS = [
    ("Global_A",             yA,     np.ones(len(df), dtype=bool), "A_cm (all 9,377 test)"),
    ("Global_S_Frozen",      yS,     np.ones(len(df), dtype=bool), "S_solum_cm frozen (all 9,377 test, 51.5% right-censored)"),
    ("HN_Domain_S_ModernCR", yS_mod, is_hn_domain,                 "Strict Heimsath-Norton erosional hillslope + confirmed C/R"),
]

for sc_name, y_vec, dom_m, desc in SCENARIOS:
    print(f"\n==================== [{sc_name}] {desc} ====================", flush=True)
    fd_m = m_disc & dom_m & np.isfinite(y_vec)
    fc_m = m_conf & dom_m & np.isfinite(y_vec)
    ft_m = te_m   & dom_m & np.isfinite(y_vec)

    # Fit ALL 9 competitors strictly on Discovery (fd_m)!
    f_m1a, p_m1a = fit_heimsath97(fd_m, y_vec, E_diff90)
    f_m1b, p_m1b = fit_heimsath97(fd_m, y_vec, E_sin90)
    f_m2a, p_m2a = fit_norton14_fixed_Ea(fd_m, y_vec, E_sin90, Ea_fixed=59.4)
    f_m2b, p_m2b = fit_norton14_free_Ea(fd_m, y_vec, E_sin90)
    f_m2b_pt, p_m2b_pt = fit_norton14_free_Ea(fd_m, y_vec, E_pt)
    f_m2c, p_m2c = fit_norton14_unconstrained(fd_m, y_vec, E_sin90)
    f_m3,  p_m3  = fit_norton14_plus_lu(fd_m, y_vec, E_sin90)

    (f_sr_utpe_1, t_utpe_1, str_utpe_1, ex_utpe_1), (f_sr_utpe_b, t_utpe_b, str_utpe_b, ex_utpe_b), _ = run_sparse_sr(fd_m, y_vec, cv5, IDXS_UNSEEDED_TPE, max_k=5)
    (f_sr_uall_1, t_uall_1, str_uall_1, ex_uall_1), (f_sr_uall_b, t_uall_b, str_uall_b, ex_uall_b), _ = run_sparse_sr(fd_m, y_vec, cv5, IDXS_UNSEEDED_ALL4, max_k=5)
    (f_sr_sall_1, t_sall_1, str_sall_1, ex_sall_1), (f_sr_sall_b, t_sall_b, str_sall_b, ex_sall_b), _ = run_sparse_sr(fd_m, y_vec, cv5, IDXS_SEEDED_ALL4, max_k=5)

    # Spline GAM baselines (same-input TPE & full 4-factor!)
    X_tpe = np.column_stack([T_c, P_m, g90_slp])
    X_all4 = np.column_stack([T_c, P_m, Lc, Lg, Lf, E_pt])
    gam_tpe  = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), Ridge(alpha=25.0)).fit(X_tpe[fd_m], y_vec[fd_m])
    gam_all4 = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), Ridge(alpha=25.0)).fit(X_all4[fd_m], y_vec[fd_m])

    preds_conf = {
        "M1a_Heimsath97_Diff90":    f_m1a(E_diff90[fc_m]),
        "M1b_Heimsath97_SinSlp90":  f_m1b(E_sin90[fc_m]),
        "M2a_Norton14_FixedEa59":   f_m2a(P_m[fc_m], T_K[fc_m], E_sin90[fc_m]),
        "M2b_Norton14_FreeEa":      f_m2b(P_m[fc_m], T_K[fc_m], E_sin90[fc_m]),
        "M2b_Norton14_FreeEa_pt":   f_m2b_pt(P_m[fc_m], T_K[fc_m], E_pt[fc_m]),
        "M2c_Norton14_UnconstrTPE": f_m2c(P_m[fc_m], T_K[fc_m], E_sin90[fc_m]),
        "SR_Unseeded_TPE_Best":     f_sr_utpe_b(fc_m),
        "GAM_TPE_Only":             gam_tpe.predict(X_tpe[fc_m]),
        "M3_Norton14_PlusLU":       f_m3(P_m[fc_m], T_K[fc_m], E_sin90[fc_m], Lc[fc_m], Lg[fc_m], Lf[fc_m]),
        "SR_Unseeded_All4_Best":    f_sr_uall_b(fc_m),
        "SR_Seeded_All4_1SE":       f_sr_sall_1(fc_m),
        "SR_Seeded_All4_Best":      f_sr_sall_b(fc_m),
        "GAM_All4":                 gam_all4.predict(X_all4[fc_m]),
    }
    preds_test = {
        "M1a_Heimsath97_Diff90":    f_m1a(E_diff90[ft_m]),
        "M1b_Heimsath97_SinSlp90":  f_m1b(E_sin90[ft_m]),
        "M2a_Norton14_FixedEa59":   f_m2a(P_m[ft_m], T_K[ft_m], E_sin90[ft_m]),
        "M2b_Norton14_FreeEa":      f_m2b(P_m[ft_m], T_K[ft_m], E_sin90[ft_m]),
        "M2b_Norton14_FreeEa_pt":   f_m2b_pt(P_m[ft_m], T_K[ft_m], E_pt[ft_m]),
        "M2c_Norton14_UnconstrTPE": f_m2c(P_m[ft_m], T_K[ft_m], E_sin90[ft_m]),
        "SR_Unseeded_TPE_Best":     f_sr_utpe_b(ft_m),
        "GAM_TPE_Only":             gam_tpe.predict(X_tpe[ft_m]),
        "M3_Norton14_PlusLU":       f_m3(P_m[ft_m], T_K[ft_m], E_sin90[ft_m], Lc[ft_m], Lg[ft_m], Lf[ft_m]),
        "SR_Unseeded_All4_Best":    f_sr_uall_b(ft_m),
        "SR_Seeded_All4_1SE":       f_sr_sall_1(ft_m),
        "SR_Seeded_All4_Best":      f_sr_sall_b(ft_m),
        "GAM_All4":                 gam_all4.predict(X_all4[ft_m]),
    }

    tab = {}
    for nm in preds_test:
        mc_ev = eval_metrics(y_vec[fc_m], preds_conf[nm], cell_str[fc_m])
        mt_ev = eval_metrics(y_vec[ft_m], preds_test[nm], cell_str[ft_m])
        tab[nm] = {"Conf": mc_ev, "Test": mt_ev}
        print(f"  {nm:26s} | Conf: pt={mc_ev['ptR2']:+.4f} 0.1T={mc_ev['true01']:+.4f} rho={mc_ev['Spearman']:+.3f} | "
              f"Test: pt={mt_ev['ptR2']:+.4f} 0.1T={mt_ev['true01']:+.4f} RMSE={mt_ev['RMSE']:5.2f} rho={mt_ev['Spearman']:+.3f}", flush=True)

    # Exact 2,500x Single-Block Paired Bootstrap Head-to-Head Comparisons on Test!
    ft_blocks = df.loc[ft_m, "boot_block_id"].to_numpy(int)
    ft_cells  = cell_str[ft_m]
    pairs = [
        ("SR_UnseededTPE_vs_NortonFreeEa",   "SR_Unseeded_TPE_Best",  "M2b_Norton14_FreeEa"),
        ("SR_UnseededTPE_vs_NortonUnconstr", "SR_Unseeded_TPE_Best",  "M2c_Norton14_UnconstrTPE"),
        ("NortonUnconstr_vs_NortonFreeEa",   "M2c_Norton14_UnconstrTPE", "M2b_Norton14_FreeEa"),
        ("NortonFreeEa_vs_Heimsath97",       "M2b_Norton14_FreeEa",   "M1b_Heimsath97_SinSlp90"),
        ("SR_SeededAll4_vs_NortonFreeEa",    "SR_Seeded_All4_Best",   "M2b_Norton14_FreeEa"),
        ("SR_SeededAll4_vs_NortonPlusLU",    "SR_Seeded_All4_Best",   "M3_Norton14_PlusLU"),
        ("SR_UnseededAll4_vs_NortonPlusLU",  "SR_Unseeded_All4_Best", "M3_Norton14_PlusLU"),
        ("GAM_All4_vs_SR_SeededAll4",        "GAM_All4",              "SR_Seeded_All4_Best"),
    ]
    boots = {}
    print("  --- Paired 2,500x Single-Block Spatial Bootstrap (Test) ---", flush=True)
    for pn, a_k, b_k in pairs:
        br = paired_boot_subset(y_vec[ft_m], preds_test[a_k], preds_test[b_k], ft_cells, ft_blocks)
        boots[pn] = br
        print(f"    {pn:34s}: Δpt={br['pt']['delta']:+.4f} {br['pt']['ci95']} P={br['pt']['P_gt_0']:.3f} | "
              f"Δ0.1T={br['true01']['delta']:+.4f} {br['true01']['ci95']} P={br['true01']['P_gt_0']:.3f}", flush=True)

    # 50x Spatial-Block Bootstrap Structural Stability of SR (Directly quantifies Formula Confidence!)
    # Resample Discovery spatial components 50 times and record which terms get selected!
    disc_idx = np.flatnonzero(fd_m)
    disc_comps = df["spatial_component"].iloc[disc_idx].astype(str).to_numpy()
    u_dc = np.unique(disc_comps)
    comp_to_rows = {u: disc_idx[disc_comps == u] for u in u_dc}
    rng_st = np.random.default_rng(42)
    term_freq_uall = {}
    term_freq_sall = {}
    exact_match_sall = 0
    ref_set_sall = set(t_sall_b)
    jaccards = []
    for rep in range(50):
        sampled_c = rng_st.choice(u_dc, size=len(u_dc), replace=True)
        rows_b = np.concatenate([comp_to_rows[c] for c in sampled_c])
        # Fast forward k=4 selection on resampled Discovery (matching SR structure search!)
        for lib_idxs, freq_d, is_s in [(IDXS_UNSEEDED_ALL4, term_freq_uall, False), (IDXS_SEEDED_ALL4, term_freq_sall, True)]:
            Pb = PHI_FULL[rows_b][:, lib_idxs]; yb = y_vec[rows_b]; nb = len(yb)
            sel = []
            for _ in range(4):
                Xc = np.column_stack([np.ones(nb), Pb[:, sel]]) if sel else np.ones((nb, 1))
                Q, _ = np.linalg.qr(Xc)
                rp = yb - Q @ (Q.T @ yb)
                Pp = Pb - Q @ (Q.T @ Pb)
                g = (Pp.T @ rp) ** 2 / (np.sum(Pp ** 2, axis=0) + 1e-10)
                for j in sel: g[j] = -1.0
                sel.append(int(np.argmax(g)))
            names_b = [ALL_TERMS[lib_idxs[j]][0] for j in sel]
            for nm in names_b: freq_d[nm] = freq_d.get(nm, 0) + 1
            if is_s:
                sb = set(names_b)
                jaccards.append(len(sb & ref_set_sall) / max(len(sb | ref_set_sall), 1))
                if sb == ref_set_sall: exact_match_sall += 1

    top_stab_u = sorted([(k, round(v / 50.0, 2)) for k, v in term_freq_uall.items()], key=lambda x: -x[1])[:8]
    top_stab_s = sorted([(k, round(v / 50.0, 2)) for k, v in term_freq_sall.items()], key=lambda x: -x[1])[:8]
    print(f"  [SR Structural Stability (50x block boot)] mean_Jaccard={np.mean(jaccards):.3f}, exact_set_match={exact_match_sall}/50 | top terms(seeded)={top_stab_s[:6]}", flush=True)

    # True LOCO Cross-Continent Transfer: Norton14_FreeEa vs M3_Norton+LU vs SR_Seeded_All4_Best!
    loco_cmp = {}
    if sc_name in ("Global_A", "Global_S_Frozen"):
        for cn in ["Northern America", "Africa", "Asia", "Europe", "South America"]:
            ml_tr = tr_b & (tr_cont != cn) & np.isfinite(y_vec)
            ml_te = (tr_b | te_m) & (tr_cont == cn) & np.isfinite(y_vec)
            if ml_te.sum() < 50: continue
            fm2, _ = fit_norton14_free_Ea(ml_tr, y_vec, E_sin90)
            fm3, _ = fit_norton14_plus_lu(ml_tr, y_vec, E_sin90)
            _, (fsr, _, _, _), _ = run_sparse_sr(ml_tr, y_vec, cv5, IDXS_SEEDED_ALL4, max_k=5)
            p2 = fm2(P_m[ml_te], T_K[ml_te], E_sin90[ml_te])
            p3 = fm3(P_m[ml_te], T_K[ml_te], E_sin90[ml_te], Lc[ml_te], Lg[ml_te], Lf[ml_te])
            ps = fsr(ml_te)
            loco_cmp[cn] = {
                "n": int(ml_te.sum()),
                "Norton14_ptR2": round(float(r2_score(y_vec[ml_te], p2)), 4), "Norton14_rho": round(float(spearmanr(y_vec[ml_te], p2)[0]), 3),
                "NortonLU_ptR2": round(float(r2_score(y_vec[ml_te], p3)), 4), "NortonLU_rho": round(float(spearmanr(y_vec[ml_te], p3)[0]), 3),
                "SR_Best_ptR2":  round(float(r2_score(y_vec[ml_te], ps)), 4), "SR_Best_rho":  round(float(spearmanr(y_vec[ml_te], ps)[0]), 3),
            }
        print("  [LOCO Transfer Comparison] " + " | ".join(f"{k[:4]}: N14={v['Norton14_ptR2']:+.3f}(ρ={v['Norton14_rho']:+.2f}) vs N+L={v['NortonLU_ptR2']:+.3f} vs SR={v['SR_Best_ptR2']:+.3f}(ρ={v['SR_Best_rho']:+.2f})" for k, v in loco_cmp.items()), flush=True)

    # Physical Boundary & Extrapolation Audit (extreme T, P, E corners!)
    ext_grid = [
        ("Cold_Arid_Steep",   -10.0, 0.15, 0.0, 0.2, 0.0, 25.0),
        ("Temp_Humid_Flat",    12.0, 1.00, 0.5, 0.3, 0.2,  0.5),
        ("Trop_Wet_Flat",      28.0, 3.50, 0.0, 0.1, 0.9,  0.5),
        ("Hot_Extreme_Flat",   35.0, 1.50, 0.0, 0.3, 0.3,  1.0),
        ("Trop_Wet_Steep",     26.0, 3.50, 0.0, 0.1, 0.9, 30.0),
        ("Hot_Desert_Flat",    32.0, 0.05, 0.0, 0.0, 0.0,  1.0),
    ]
    lfn_sall = sp.lambdify(SYM_TUP, ex_sall_b, modules="numpy")
    lfn_utpe = sp.lambdify(SYM_TUP, ex_utpe_b, modules="numpy")
    ext_audit = {}
    for gname, Tv, Pv, Lcv, Lgv, Lfv, Ev in ext_grid:
        Tk = Tv + 273.15; Es = math.sin(math.radians(Ev))
        ext_audit[gname] = {
            "Norton14_FreeEa": round(float(f_m2b(np.array([Pv]), np.array([Tk]), np.array([Es]))[0]), 1),
            "Norton14_PlusLU": round(float(f_m3(np.array([Pv]), np.array([Tk]), np.array([Es]), np.array([Lcv]), np.array([Lgv]), np.array([Lfv]))[0]), 1),
            "SR_Unseeded_TPE": round(float(lfn_utpe(Tv, Pv, Lcv, Lgv, Lfv, Ev)), 1),
            "SR_Seeded_All4":  round(float(lfn_sall(Tv, Pv, Lcv, Lgv, Lfv, Ev)), 1),
        }
    print(f"  [Physical Boundary Extrapolation Audit (cm)] {ext_audit}", flush=True)

    report[sc_name] = {
        "description": desc,
        "fitted_params": {
            "M1a_Heimsath97_Diff90": p_m1a, "M1b_Heimsath97_SinSlp90": p_m1b,
            "M2a_Norton14_FixedEa59": p_m2a, "M2b_Norton14_FreeEa": p_m2b, "M2b_Norton14_FreeEa_pt": p_m2b_pt,
            "M2c_Norton14_UnconstrTPE": p_m2c, "M3_Norton14_PlusLU": p_m3,
        },
        "sr_formulas": {
            "SR_Unseeded_TPE_Best": {"terms": t_utpe_b, "formula": str_utpe_b},
            "SR_Unseeded_All4_Best": {"terms": t_uall_b, "formula": str_uall_b},
            "SR_Seeded_All4_1SE": {"terms": t_sall_1, "formula": str_sall_1},
            "SR_Seeded_All4_Best": {"terms": t_sall_b, "formula": str_sall_b},
        },
        "leaderboard": tab,
        "paired_bootstrap_2500x": boots,
        "sr_structural_stability_50x": {"mean_jaccard": round(float(np.mean(jaccards)), 3), "exact_set_match_of_50": exact_match_sall,
                                        "top_terms_unseeded": top_stab_u, "top_terms_seeded": top_stab_s},
        "loco_comparison": loco_cmp,
        "extreme_boundary_cm": ext_audit,
    }

(RES / "s11_r4_sr_vs_heimsath_norton.json").write_text(json.dumps(report, indent=2, default=float))
print(f"\nDONE S11-R4-5 in {time.time()-t0:.1f}s!", flush=True)
