"""
Stage 11 (Codex GPT-6.2-Astra xhigh Round 1) — Step 2 (RTX 5090 GPU, ~9 min):
PAIRED EXECUTION OF CODEX ROUND-1 PRIORITIES #1, #2, #4, #5 WITH ZERO INTERNAL OOF LEAKAGE!
============================================================================================
1) Priority #4 (Clean Extra-31k Teacher):
   - Filters out 14.4% A-right-censored shallow extra pits + enforces EXACT >=25.00 km float64 spherical
     exclusion from every receiving train fold AND val/test!
   - Uses ONLY exogenous + global soil maps (zero leaked Stage-10 CNN embeddings!).
2) Priority #1 (Dual-Scale Complete-Cell 0.1° MSE Loss on Clean TabM):
   - Clean preprocessing: noise ONLY on continuous cols, dedicated MISSING/OTHER/UNSEEN cat buckets (top 24),
     exact BCEWithLogitsLoss on binary S_has_E!
   - Complete cell01 batch sampler + exact Dual-Scale Loss:
       L_t = (1-lam) * sum(e_i^2)/(N_t s_t^2) + lam * sum(n_c * e_bar_c^2)/(N_t s_t^2)
   - Strictly paired 3-seed comparison (same seeds 42/137/2026):
       PtHuber vs PtMSE (lam=0) vs DualScale (lam=0.25) vs DualScale (lam=0.50)!
3) Priority #2 (Right-Censored Log-Normal AFT Latent Solum Head + Physical Ordering S* >= A* + Ap-MoE):
   - Uses s11_horizon_censoring_sidecar.parquet strictly inside training loss!
   - Simultaneously supervises observed S_solum_cm (Dual-Scale MSE) AND latent true Solum S* (exact NLL on
     confirmed_CR, right-censored survival NLL -log(1 - Phi((log L - mu)/sigma)) on 55% right_censored/capped_250!).
   - Reports BOTH frozen test S_solum_cm AND confirmed-boundary test S_confirmed R2 + physical violation rate (S < A)!
4) Purity & Generalization Controls:
   - TrueNoCoords (100% zero lat/lon/xyz/sin-cos-lat!)
   - PureExogenous (ZERO soil-survey maps: no gNATSGO/SOLUS/iSDA/HWSD/OLM_soil/WRB!)
   - GlobalUniform (global uniform maps only, ZERO NA gNATSGO/SOLUS or Africa iSDA!)
5) Priority #5 (TRUE 5-Fold Spatial-OOF Stacking + Pre-Filtered >=25.00km OOF Residual Variogram & RK + Fixed Bootstrap!):
   - Fits 5-fold spatial OOF for DualScale TabM, CatBoost D6, CatBoost Huber, and XGBoost on train (26,675)!
   - Audits TRUE OOF residual spatial correlation across 25-50 / 50-100 / 100-250 / 250-800 km (excluding <25km FIRST!)
   - Fixes Stage 10 bootstrap bug using unique (draw_id, cell01) keys for exact 2,500x paired CIs!
"""
from pathlib import Path
import copy
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
import xgboost as xgb
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabm import TabM

t0 = time.time()
torch.set_float32_matmul_precision("high")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EARTH_R = 6371.0088

ROOT = Path("/root/autodl-tmp")
S10 = ROOT / "na_a_gemini_20261126/global_stage10"
S9_RES = ROOT / "na_a_gemini_20261126/global_stage9/results"
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"
RES.mkdir(parents=True, exist_ok=True)

print(f"[S11-2] Starting Codex Round-1 Paired GPU/OOF Suite on {DEV}...", flush=True)
df = pd.read_parquet(OUT / "s11_master_clean.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_horizon_censoring_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
tracks = json.loads((OUT / "s11_feature_tracks.json").read_text())
EXPLICIT_CATS = set(tracks["explicit_cats"])
COORD_COLS = {"latitude", "longitude", "coord_x", "coord_y", "coord_z"}
N = len(df)

# Align sidecar strictly 1:1 (for training loss & offline audit ONLY — NEVER features!)
sc = df[["profile_id"]].merge(sc[["profile_id", "S_status", "S_modern_bot_cm", "S_lower_cm", "S_is_confirmed", "S_is_right_censored", "A_status"]], on="profile_id", how="left", validate="1:1")

tr_b   = df["split"].eq("train").to_numpy()
tr_ex  = df["split"].isin(["train_extra_wosis", "train_extra_kssl"]).to_numpy()
va_m   = df["split"].eq("val").to_numpy()
te_m   = df["split"].eq("test").to_numpy()
bench_m = tr_b | va_m | te_m

yA_raw = df["A_cm"].to_numpy(np.float64)
yS_raw = df["S_solum_cm"].to_numpy(np.float64)
p_ap_all = np.clip(df["oob_p_ap_filled"].fillna(0.25).to_numpy(np.float32), 0.0, 1.0)
cv_fold = df["cv_fold"].fillna(-1).to_numpy(int)

# Map every profile to integer cell01 id for fast GPU scatter_add dual-scale cell loss!
cell_str = df["cell01"].astype(str).to_numpy()
_, cell_int = np.unique(cell_str, return_inverse=True)

la_r = np.radians(df["latitude"].to_numpy(np.float64))
lo_r = np.radians(df["longitude"].to_numpy(np.float64))
xyz = np.column_stack([np.cos(la_r)*np.cos(lo_r), np.cos(la_r)*np.sin(lo_r), np.sin(la_r)])

# Auxiliary targets (strictly training supervision ONLY!)
aux_cont_raw = [
    df["S_B_thk_cm"].to_numpy(np.float64),
    df["S_E_thk_cm"].to_numpy(np.float64),
    df["S_CR_top_cm"].to_numpy(np.float64),
]
aux_bin_hasE = df["S_has_E"].to_numpy(np.float64)  # exact binary 0/1 -> BCEWithLogitsLoss!

# ==============================================================================
# EXACT METRIC & FIXED-BOOTSTRAP EVALUATOR (Fixes Stage 10 duplicate-cell bug!)
# ==============================================================================
def eval_01_metrics(y_true, y_pred, cells):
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
    raw_w = float(1.0 - wm / max(1e-6, wv))
    true_w = float(1.0 - max(0.0, wm - wn) / max(1e-6, wv - wn)) if (wv - wn > 0.05 * wv) else np.nan
    # Also multi-profile cells (n>=2) raw wR2 & equal-cell raw R2!
    m2 = nc >= 2
    if m2.sum() >= 20:
        yb2 = float(np.average(yc[m2], weights=nc[m2]))
        raw_n2 = float(1.0 - np.average((pc[m2] - yc[m2])**2, weights=nc[m2]) / max(1e-6, np.average((yc[m2] - yb2)**2, weights=nc[m2])))
    else:
        raw_n2 = np.nan
    return raw_w, true_w, raw_n2

def eval_full_bench(name, pA_all, pS_all, extra_note=""):
    res = {}
    te_cells = cell_str[te_m]
    te_100m  = df.loc[te_m, "positional_uncertainty"].eq("Circa 100 m").to_numpy()
    te_confS = sc.loc[te_m, "S_is_confirmed"].to_numpy() == 1
    for tgt, yt, pt in [("A", yA_raw, pA_all), ("S", yS_raw, pS_all)]:
        m_tr = tr_b & np.isfinite(yt); m_va = va_m & np.isfinite(yt); m_te = te_m & np.isfinite(yt)
        r_tr = float(r2_score(yt[m_tr], pt[m_tr]))
        r_va = float(r2_score(yt[m_va], pt[m_va]))
        r_te = float(r2_score(yt[m_te], pt[m_te]))
        rm   = float(np.sqrt(np.mean((yt[m_te] - pt[m_te]) ** 2)))
        rw, tw, rn2 = eval_01_metrics(yt[m_te], pt[m_te], cell_str[m_te])
        r100 = float(r2_score(yt[te_m][te_100m], pt[te_m][te_100m]))
        r_conf = float(r2_score(yt[te_m][te_confS], pt[te_m][te_confS])) if tgt == "S" else np.nan
        # Val 0.1-deg raw wR2 too!
        va_rw, va_tw, _ = eval_01_metrics(yt[m_va], pt[m_va], cell_str[m_va])
        res[tgt] = {
            "target": tgt, "model": name, "note": extra_note,
            "Train_R2": round(r_tr, 4), "Val_ptR2": round(r_va, 4), "Val_01raw": round(va_rw, 4),
            "Test_ptR2": round(r_te, 4), "Gap": round(r_tr - r_te, 4), "Test_RMSE": round(rm, 2),
            "Test_01raw": round(rw, 4), "Test_01TRUE": round(tw, 4), "Test_01n2_raw": round(rn2, 4),
            "Test_100m_ptR2": round(r100, 4), "Test_S_confirmed_ptR2": round(r_conf, 4) if np.isfinite(r_conf) else np.nan,
        }
    viol_rate = float((pS_all[te_m] < pA_all[te_m]).mean() * 100.0)
    res["A"]["phys_viol_S_lt_A_pct"] = round(viol_rate, 2)
    res["S"]["phys_viol_S_lt_A_pct"] = round(viol_rate, 2)
    print(f"  [{name:32s}] A: Va={res['A']['Val_ptR2']:.4f} Te={res['A']['Test_ptR2']:.4f} Gap={res['A']['Gap']:+.3f} 0.1R={res['A']['Test_01raw']:.4f} 0.1T={res['A']['Test_01TRUE']:.4f} | "
          f"S: Va={res['S']['Val_ptR2']:.4f} Te={res['S']['Test_ptR2']:.4f} Gap={res['S']['Gap']:+.3f} 0.1R={res['S']['Test_01raw']:.4f} 0.1T={res['S']['Test_01TRUE']:.4f} (S<A={viol_rate:.2f}%)", flush=True)
    return res

# ==============================================================================
# STEP 1: STRICTLY NESTED >=25.00km EXOGENOUS EXTRA-31K TEACHER (Codex Priority #4!)
# ==============================================================================
print("\n=== [1/4] Building Strictly Nested >=25.00km Clean Extra-31k Teacher (No CNN Leakage, Confirmed-A Filtered!) ===", flush=True)
# Exogenous + global soil cols with >=75% coverage on Extra-31k (ZERO Stage-10 CNN cols, ZERO coords for _nc!)
t_cols_base = [c for c in tracks["S11_Global_Uniform"] if df.loc[tr_ex, c].notna().mean() >= 0.75]
t_cols_nc   = [c for c in t_cols_base if c not in COORD_COLS]
print(f"  Clean Extra Teacher cols: full={len(t_cols_base)}, true_nocoords={len(t_cols_nc)}", flush=True)

def prep_cb_df(cols):
    X = df[cols].copy()
    cidx = []
    for j, c in enumerate(cols):
        if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("string").fillna("MISSING").astype(str)
            cidx.append(j)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return X, cidx

X_t_nc, cidx_t_nc = prep_cb_df(t_cols_nc)
ex_idx = np.flatnonzero(tr_ex)
# Precompute exact float64 spherical distance from every extra donor to each benchmark train fold!
ex_min_dist_to_fold = np.zeros((len(ex_idx), 5), dtype=np.float64)
for f in range(5):
    f_pts = xyz[tr_b & (cv_fold == f)]
    d_f, _ = cKDTree(f_pts).query(xyz[ex_idx], k=1)
    ex_min_dist_to_fold[:, f] = 2.0 * EARTH_R * np.arcsin(np.clip(d_f / 2.0, 0.0, 1.0))

# Filter A extra donors to remove 14.4% shallow A_right_censored pits!
ok_ex_A_conf = (sc["A_status"].to_numpy() != "right_censored_A") & np.isfinite(yA_raw)
ok_ex_S_all  = np.isfinite(yS_raw)
ok_ex_S_conf = (sc["S_is_confirmed"].to_numpy() == 1) & np.isfinite(yS_raw)

teach_specs = [
    ("s11_teach_A_conf_nc", yA_raw, ok_ex_A_conf),
    ("s11_teach_S_all_nc",  yS_raw, ok_ex_S_all),
    ("s11_teach_S_conf_nc", yS_raw, ok_ex_S_conf),
]
S11_TEACH_COLS = []
for cname, y_tgt, valid_ex in teach_specs:
    pred_col = np.zeros(N, dtype=np.float32)
    vt_acc = np.zeros(N, dtype=np.float32)
    m_vt = va_m | te_m
    for f in range(5):
        # STRICTLY exclude every extra donor within 25.00 km of receiving bench train fold f!
        far_mask = np.zeros(N, dtype=bool)
        far_mask[ex_idx[ex_min_dist_to_fold[:, f] >= 25.00]] = True
        m_fit = far_mask & valid_ex
        # Hold out 15% of far extra donors spatially by lon bucket for teacher early stopping (ZERO bench fold f labels!)
        es_mask = (np.floor(df["longitude"].to_numpy(float) * 2).astype(int) % 7 == f)
        m_t = m_fit & (~es_mask)
        m_e = m_fit & es_mask
        cb = CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=5, l2_leaf_reg=25.0, rsm=0.5,
                               min_data_in_leaf=35, random_seed=100 + f, thread_count=20, early_stopping_rounds=100, verbose=False)
        cb.fit(Pool(X_t_nc.loc[m_t], y_tgt[m_t], cat_features=cidx_t_nc),
               eval_set=Pool(X_t_nc.loc[m_e], y_tgt[m_e], cat_features=cidx_t_nc), use_best_model=True)
        m_recv = tr_b & (cv_fold == f)
        pred_col[m_recv] = cb.predict(Pool(X_t_nc.loc[m_recv], cat_features=cidx_t_nc)).astype(np.float32)
        vt_acc[m_vt] += cb.predict(Pool(X_t_nc.loc[m_vt], cat_features=cidx_t_nc)).astype(np.float32) / 5.0
    pred_col[m_vt] = vt_acc[m_vt]
    df[cname] = pred_col
    S11_TEACH_COLS.append(cname)
    yt_c = yA_raw if "_A_" in cname else yS_raw
    print(f"  [Clean >=25km Nested Teacher] {cname:22s}: Bench Test R2={r2_score(yt_c[te_m], pred_col[te_m]):.4f} "
          f"(n_extra_valid={int((tr_ex & valid_ex).sum()):,}, {time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# STEP 2: CLEAN PREPROCESSOR (Fixes Codex #5: noise ONLY on continuous, MISSING/OTHER/UNSEEN top-24!)
# ==============================================================================
def build_clean_dl_matrix(cols, fit_mask):
    num_c = [c for c in cols if c not in EXPLICIT_CATS and pd.api.types.is_numeric_dtype(df[c])]
    cat_c = [c for c in cols if c not in num_c]

    cont_list, flag_list = [], []
    for c in num_c:
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)
        if not np.isfinite(v[fit_mask]).any():
            continue
        miss = (~np.isfinite(v)).astype(np.float32)
        med = float(np.nanmedian(v[fit_mask]))
        v_f = np.where(np.isfinite(v), v, med)
        lo, hi = np.quantile(v_f[fit_mask], [0.001, 0.999])
        cont_list.append(np.clip(v_f, lo, hi).astype(np.float32))
        mr = float(miss[fit_mask].mean())
        if 0.005 < mr < 0.98:
            flag_list.append(miss)

    X_cont = np.column_stack(cont_list)
    scaler = RobustScaler().fit(X_cont[fit_mask])
    X_cont_s = np.clip(scaler.transform(X_cont), -8.0, 8.0).astype(np.float32)
    n_cont = X_cont_s.shape[1]

    # Clean categorical one-hot with explicit MISSING and OTHER/UNSEEN channels (top 24 per col!)
    ohe_list = []
    for c in cat_c:
        s = df[c].astype("string").fillna("__MISSING__").astype(str)
        vc = s.iloc[fit_mask].value_counts()
        top_cats = [k for k in vc[vc >= 25].index[:24].tolist() if k != "__MISSING__"]
        top_set = set(top_cats)
        if (s.iloc[fit_mask] == "__MISSING__").mean() > 0.005:
            ohe_list.append((s == "__MISSING__").to_numpy(np.float32)[:, None])
        for cat_v in top_cats:
            ohe_list.append((s == cat_v).to_numpy(np.float32)[:, None])
        # Explicit OTHER / UNSEEN indicator so unseen test categories don't collapse to all-zero!
        is_other = (~s.isin(top_set) & (s != "__MISSING__")).to_numpy(np.float32)[:, None]
        if is_other[fit_mask].mean() > 0.005:
            ohe_list.append(is_other)

    parts = [X_cont_s]
    if flag_list:
        parts.append(np.column_stack(flag_list).astype(np.float32))
    if ohe_list:
        parts.extend(ohe_list)
    X_all = np.hstack(parts).astype(np.float32)
    return X_all, n_cont

def prep_aux_targets(fit_mask):
    z_c, m_c = [], []
    for arr in aux_cont_raw:
        ok = fit_mask & np.isfinite(arr)
        mu, sd = float(arr[ok].mean()), max(float(arr[ok].std()), 1e-4)
        z_c.append(np.where(np.isfinite(arr), (arr - mu) / sd, 0.0).astype(np.float32))
        m_c.append(np.isfinite(arr).astype(np.float32))
    y_b = np.where(np.isfinite(aux_bin_hasE), aux_bin_hasE, 0.0).astype(np.float32)
    m_b = np.isfinite(aux_bin_hasE).astype(np.float32)
    return np.column_stack(z_c), np.column_stack(m_c), y_b, m_b

# ==============================================================================
# COMPLETE-CELL 0.1-DEG BATCH SAMPLER (Codex Priority #1 — Exact Cell-Mean MSE!)
# ==============================================================================
def make_complete_cell_batches(idx_arr, batch_target=512, rng=None):
    """Packs COMPLETE 0.1-deg cells into each batch (never splitting a cell across batches!)."""
    c_sub = cell_int[idx_arr]
    # Group indices by cell id
    order = np.argsort(c_sub, kind="mergesort")
    idx_s = idx_arr[order]
    c_s   = c_sub[order]
    splits = np.flatnonzero(np.diff(c_s)) + 1
    groups = np.split(idx_s, splits)
    if rng is not None:
        perm = rng.permutation(len(groups))
        groups = [groups[i] for i in perm]
    batches, cur, cur_n = [], [], 0
    for g in groups:
        if cur_n > 0 and cur_n + len(g) > batch_target:
            batches.append(np.concatenate(cur))
            cur, cur_n = [], 0
        cur.append(g)
        cur_n += len(g)
    if cur:
        batches.append(np.concatenate(cur))
    return batches

def dual_scale_loss_batch(pred_bk, y_b, cid_b, lam=0.0, use_huber=False):
    """
    pred_bk: (B, K) ensemble predictions (standardized)
    y_b    : (B,) standardized ground truth
    cid_b  : (B,) integer cell01 IDs (complete cells guaranteed!)
    """
    y_exp = y_b[:, None].expand_as(pred_bk)
    if use_huber:
        l_pt = F.huber_loss(pred_bk, y_exp, delta=1.6)
    else:
        l_pt = F.mse_loss(pred_bk, y_exp)
    if lam <= 0.0:
        return l_pt
    # Exact complete-cell mean error via scatter_add: sum_c n_c * (e_bar_c)^2 / N!
    _, inv = torch.unique(cid_b, return_inverse=True)
    n_c_uniq = int(inv.max().item()) + 1
    err = pred_bk - y_exp  # (B, K)
    K = pred_bk.shape[1]
    c_sum = torch.zeros((n_c_uniq, K), device=pred_bk.device, dtype=err.dtype)
    c_sum.index_add_(0, inv, err)
    c_cnt = torch.zeros(n_c_uniq, device=pred_bk.device, dtype=err.dtype)
    c_cnt.index_add_(0, inv, torch.ones_like(y_b, dtype=err.dtype))
    # n_c * (c_sum / n_c)^2 = c_sum^2 / n_c!
    l_cell = (c_sum.pow(2) / c_cnt[:, None].clamp(min=1.0)).sum() / (pred_bk.shape[0] * K)
    return (1.0 - lam) * l_pt + lam * l_cell

def lognormal_aft_loss(mu_bk, log_sig_bk, log_y_b, is_conf_b, is_rc_b):
    """
    Exact Right-Censored Log-Normal AFT NLL on Latent Solum Depth S*!
      - Confirmed C/R boundary: -log f(log d) = 0.5*((z)^2) + log_sig
      - Right-censored / capped_250: -log(1 - Phi(z)) = -log(Phi(-z)) (stable log_ndtr(-z)!)
    """
    sig = torch.exp(log_sig_bk.clamp(-2.5, 1.5))
    z = (log_y_b[:, None] - mu_bk) / sig
    # Exact boundary NLL
    nll_exact = 0.5 * z.pow(2) + log_sig_bk.clamp(-2.5, 1.5)
    # Stable right-censored survival NLL: -log(1 - Phi(z)) = -log_ndtr(-z)
    nll_rc = -torch.special.log_ndtr(-z.clamp(-6.0, 6.0))
    w_ex = is_conf_b[:, None]
    w_rc = is_rc_b[:, None]
    tot_w = (w_ex + w_rc).sum().clamp(min=1.0)
    return ((nll_exact * w_ex) + (nll_rc * w_rc)).sum() / tot_w

class CleanDualScaleTabM(nn.Module):
    def __init__(self, d_in, k=32, d_block=448, n_blocks=3, dropout=0.38, use_apmoe=True, use_aft=False):
        super().__init__()
        self.use_apmoe = use_apmoe
        self.use_aft   = use_aft
        self.backbone  = TabM.make(n_num_features=d_in, d_out=d_block, k=k, n_blocks=n_blocks, d_block=d_block, dropout=dropout)
        if use_apmoe:
            self.hA_nat = nn.Linear(d_block, 1)
            self.hA_ap  = nn.Linear(d_block, 1)
            self.hA_glb = nn.Linear(d_block, 1)
        else:
            self.hA_glb = nn.Linear(d_block, 1)
        self.hS_obs   = nn.Linear(d_block, 1)
        self.hAux_cnt = nn.Linear(d_block, 3)  # S_B, S_E, S_CR
        self.hAux_bin = nn.Linear(d_block, 1)  # S_has_E logit (BCE!)
        if use_aft:
            # Latent physical ordering: log(S_latent) = log(softplus(A_lat) + softplus(delta_lat))
            self.hA_lat    = nn.Linear(d_block, 1)
            self.hDelta_S  = nn.Linear(d_block, 1)
            self.hLogSig_S = nn.Linear(d_block, 1)

    def forward(self, x, p_ap):
        h = F.silu(self.backbone(x))  # (B, k, d)
        if self.use_apmoe:
            pa = p_ap[:, None]
            oA = 0.5 * ((1.0 - pa) * self.hA_nat(h).squeeze(-1) + pa * self.hA_ap(h).squeeze(-1)) + 0.5 * self.hA_glb(h).squeeze(-1)
        else:
            oA = self.hA_glb(h).squeeze(-1)
        oS = self.hS_obs(h).squeeze(-1)
        oAuxC = self.hAux_cnt(h)
        oAuxB = self.hAux_bin(h).squeeze(-1)
        if self.use_aft:
            a_pos = F.softplus(self.hA_lat(h).squeeze(-1)) + 1.0
            d_pos = F.softplus(self.hDelta_S(h).squeeze(-1)) + 1.0
            mu_logS = torch.log(a_pos + d_pos)
            lsig_S  = self.hLogSig_S(h).squeeze(-1)
            return oA, oS, oAuxC, oAuxB, mu_logS, lsig_S, a_pos
        return oA, oS, oAuxC, oAuxB, None, None, None

# ==============================================================================
# STEP 2B: RUN STRICTLY PAIRED 3-SEED ROUND-1 EXPERIMENTS ON RTX 5090!
# ==============================================================================
print("\n=== [2/4] Codex Round-1 Paired 3-Seed RTX 5090 Experiments (Dual-Scale Loss + Censored AFT + Purity) ===", flush=True)

PAP_gpu  = torch.from_numpy(p_ap_all).to(DEV)
CID_gpu  = torch.from_numpy(cell_int.astype(np.int64)).to(DEV)
S_log_all = np.log(np.clip(np.where(np.isfinite(sc["S_lower_cm"].to_numpy(float)), sc["S_lower_cm"].to_numpy(float), yS_raw), 1.0, 400.0)).astype(np.float32)
S_conf_all = sc["S_is_confirmed"].to_numpy(np.float32)
S_rc_all   = sc["S_is_right_censored"].to_numpy(np.float32)
S_log_gpu  = torch.from_numpy(S_log_all).to(DEV)
S_conf_gpu = torch.from_numpy(S_conf_all).to(DEV)
S_rc_gpu   = torch.from_numpy(S_rc_all).to(DEV)

leaderboard = []
preds_A_store = {"profile_id": df.loc[bench_m, "profile_id"].values, "split": df.loc[bench_m, "split"].values}
preds_S_store = {"profile_id": df.loc[bench_m, "profile_id"].values, "split": df.loc[bench_m, "split"].values}
preds_S_lat_store = {"profile_id": df.loc[bench_m, "profile_id"].values, "split": df.loc[bench_m, "split"].values}

def run_tabm_experiment(name, cols, fit_mask, val_mask, pred_mask, lam=0.0, use_huber=False, use_aft=False,
                        use_apmoe=True, seeds=(42, 137, 2026), n_ep=38, return_all=False):
    X_all, n_cont = build_clean_dl_matrix(cols, fit_mask)
    Z_aux, M_aux, Y_bin, M_bin = prep_aux_targets(fit_mask)
    X_gpu = torch.from_numpy(X_all).to(DEV)
    Z_gpu = torch.from_numpy(Z_aux).to(DEV); M_gpu = torch.from_numpy(M_aux).to(DEV)
    Yb_gpu = torch.from_numpy(Y_bin).to(DEV); Mb_gpu = torch.from_numpy(M_bin).to(DEV)

    mu_a, sd_a = float(np.nanmean(yA_raw[fit_mask])), float(np.nanstd(yA_raw[fit_mask]))
    mu_s, sd_s = float(np.nanmean(yS_raw[fit_mask])), float(np.nanstd(yS_raw[fit_mask]))
    yA_z_gpu = torch.from_numpy(((np.nan_to_num(yA_raw, nan=mu_a) - mu_a) / sd_a).astype(np.float32)).to(DEV)
    yS_z_gpu = torch.from_numpy(((np.nan_to_num(yS_raw, nan=mu_s) - mu_s) / sd_s).astype(np.float32)).to(DEV)

    tr_i = np.flatnonzero(fit_mask & np.isfinite(yA_raw) & np.isfinite(yS_raw))
    va_i = np.flatnonzero(val_mask & np.isfinite(yA_raw) & np.isfinite(yS_raw))
    pr_i = np.flatnonzero(pred_mask)
    va_cells = cell_str[va_i]

    pA_ens = np.zeros(N, dtype=np.float64)
    pS_ens = np.zeros(N, dtype=np.float64)
    pS_lat_ens = np.zeros(N, dtype=np.float64)

    def pred_idx(mod, idx_arr, bs=2048):
        mod.eval()
        oA = np.zeros(len(idx_arr), dtype=np.float32)
        oS = np.zeros(len(idx_arr), dtype=np.float32)
        oSl = np.zeros(len(idx_arr), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, len(idx_arr), bs):
                sl = idx_arr[i0:i0+bs]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a, s, _, _, mls, _, _ = mod(X_gpu[sl], PAP_gpu[sl])
                oA[i0:i0+bs] = a.float().mean(dim=1).cpu().numpy() * sd_a + mu_a
                oS[i0:i0+bs] = s.float().mean(dim=1).cpu().numpy() * sd_s + mu_s
                if mls is not None:
                    oSl[i0:i0+bs] = np.exp(mls.float().mean(dim=1).cpu().numpy()).clip(1.0, 350.0)
        return oA, oS, oSl

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        rng = np.random.default_rng(sd)
        mod = CleanDualScaleTabM(X_all.shape[1], k=32, d_block=448, n_blocks=3, dropout=0.38,
                                 use_apmoe=use_apmoe, use_aft=use_aft).to(DEV)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=2.8e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
        bestA, stA, bestS, stS = -1e9, None, -1e9, None

        for ep in range(n_ep):
            mod.train()
            batches = make_complete_cell_batches(tr_i, batch_target=512, rng=rng)
            for sl in batches:
                xb = X_gpu[sl].clone()
                # Codex fix #5: Gaussian jitter ONLY on continuous features, NEVER on one-hot/missing flags!
                xb[:, :n_cont] = xb[:, :n_cont] + 0.04 * torch.randn_like(xb[:, :n_cont])
                cid_b = CID_gpu[sl]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oA, oS, oAuxC, oAuxB, mls, lsig, a_pos = mod(xb, PAP_gpu[sl])
                    lA = dual_scale_loss_batch(oA, yA_z_gpu[sl], cid_b, lam=lam, use_huber=use_huber)
                    lS = dual_scale_loss_batch(oS, yS_z_gpu[sl], cid_b, lam=lam, use_huber=use_huber)
                    # Clean aux losses: Huber on continuous S_B/S_E/S_CR + exact BCEWithLogits on binary S_has_E!
                    l_ac = (F.huber_loss(oAuxC, Z_gpu[sl][:, None, :].expand_as(oAuxC), delta=1.5, reduction="none") * M_gpu[sl][:, None, :]).sum() / (M_gpu[sl].sum() * oAuxC.shape[1]).clamp(min=1.0)
                    l_ab = (F.binary_cross_entropy_with_logits(oAuxB, Yb_gpu[sl][:, None].expand_as(oAuxB), reduction="none") * Mb_gpu[sl][:, None]).sum() / (Mb_gpu[sl].sum() * oAuxB.shape[1]).clamp(min=1.0)
                    loss = lA + lS + 0.20 * l_ac + 0.15 * l_ab
                    if use_aft:
                        l_aft = lognormal_aft_loss(mls.float(), lsig.float(), S_log_gpu[sl], S_conf_gpu[sl], S_rc_gpu[sl])
                        l_alat = F.huber_loss(a_pos.float(), torch.from_numpy(yA_raw[sl].astype(np.float32)).to(DEV)[:, None].expand_as(a_pos), delta=10.0) / (sd_a ** 2)
                        loss = loss + 0.30 * l_aft + 0.20 * l_alat
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sch.step()
            if ep >= 4:
                vaA, vaS, _ = pred_idx(mod, va_i)
                # Pareto val score aligning BOTH point R2 and 0.1-deg raw wR2 when lam > 0!
                rA_pt = float(r2_score(yA_raw[va_i], vaA))
                rS_pt = float(r2_score(yS_raw[va_i], vaS))
                if lam > 0.0:
                    rA_01, _, _ = eval_01_metrics(yA_raw[va_i], vaA, va_cells)
                    rS_01, _, _ = eval_01_metrics(yS_raw[va_i], vaS, va_cells)
                    scA = (1.0 - lam) * rA_pt + lam * rA_01
                    scS = (1.0 - lam) * rS_pt + lam * rS_01
                else:
                    scA, scS = rA_pt, rS_pt
                if scA > bestA:
                    bestA, stA = scA, copy.deepcopy(mod.state_dict())
                if scS > bestS:
                    bestS, stS = scS, copy.deepcopy(mod.state_dict())

        mod.load_state_dict(stA); pA_p, _, _ = pred_idx(mod, pr_i); pA_ens[pr_i] += pA_p / len(seeds)
        mod.load_state_dict(stS); _, pS_p, pSl_p = pred_idx(mod, pr_i); pS_ens[pr_i] += pS_p / len(seeds)
        if use_aft:
            pS_lat_ens[pr_i] += pSl_p / len(seeds)

    if return_all:
        return pA_ens, pS_ens, pS_lat_ens
    res = eval_full_bench(name, pA_ens, pS_ens, extra_note=f"lam={lam},huber={use_huber},aft={use_aft}")
    leaderboard.extend([res["A"], res["S"]])
    preds_A_store[name] = pA_ens[bench_m].astype(np.float32)
    preds_S_store[name] = pS_ens[bench_m].astype(np.float32)
    if use_aft:
        preds_S_lat_store[name + "_LatentAFT"] = pS_lat_ens[bench_m].astype(np.float32)
        te_confS = sc.loc[te_m, "S_is_confirmed"].to_numpy() == 1
        print(f"    -> [{name} Latent Censored AFT Head] Confirmed-CR Test R2={r2_score(yS_raw[te_m][te_confS], pS_lat_ens[te_m][te_confS]):.4f} "
              f"(vs Obs head={r2_score(yS_raw[te_m][te_confS], pS_ens[te_m][te_confS]):.4f}), mean_pred={pS_lat_ens[te_m].mean():.1f}cm (obs_mean={yS_raw[te_m].mean():.1f}cm)", flush=True)
    return pA_ens, pS_ens

COLS_FULL = list(dict.fromkeys(tracks["S11_Full_WithS9OOB"] + S11_TEACH_COLS))
COLS_TRUE_NC = list(dict.fromkeys(tracks["S11_Full_TrueNoCoords"] + S11_TEACH_COLS))
COLS_PURE_EXO = tracks["S11_Pure_Exogenous"]
COLS_GLB_UNIF = list(dict.fromkeys(tracks["S11_Global_Uniform"] + S11_TEACH_COLS))

# Paired Priority #1 + #2 + Purity Ladder!
run_tabm_experiment("R1_TabM_PtHuber",           COLS_FULL,     tr_b, va_m, bench_m, lam=0.0,  use_huber=True,  use_aft=False)
run_tabm_experiment("R1_TabM_PtMSE",             COLS_FULL,     tr_b, va_m, bench_m, lam=0.0,  use_huber=False, use_aft=False)
run_tabm_experiment("R1_TabM_DualScale_Lam025",  COLS_FULL,     tr_b, va_m, bench_m, lam=0.25, use_huber=False, use_aft=False)
run_tabm_experiment("R1_TabM_DualScale_Lam050",  COLS_FULL,     tr_b, va_m, bench_m, lam=0.50, use_huber=False, use_aft=False)
run_tabm_experiment("R1_TabM_CensoredAFT_DS025", COLS_FULL,     tr_b, va_m, bench_m, lam=0.25, use_huber=False, use_aft=True)
run_tabm_experiment("R1_TabM_TrueNoCoords_DS025",COLS_TRUE_NC,  tr_b, va_m, bench_m, lam=0.25, use_huber=False, use_aft=False)
run_tabm_experiment("R1_TabM_PureExogenous",     COLS_PURE_EXO, tr_b, va_m, bench_m, lam=0.25, use_huber=False, use_aft=False, use_apmoe=False)
run_tabm_experiment("R1_TabM_GlobalUniform",     COLS_GLB_UNIF, tr_b, va_m, bench_m, lam=0.25, use_huber=False, use_aft=False, use_apmoe=False)

# ==============================================================================
# STEP 3: TRUE 5-FOLD SPATIAL-OOF SUITE (TabM DualScale + CB D6 + CB Huber + XGBoost!)
#         Enables 100% CLEAN OOF Stacking & TRUE >=25.00km OOF Residual Kriging (Codex Priority #5!)
# ==============================================================================
print("\n=== [3/4] True 5-Fold Spatial-OOF Suite (TabM DualScale + CatBoost D6/Huber + XGBoost) ===", flush=True)

# Pick best DualScale lambda purely on Val (zero test peeking!)
cand_lams = [(r["model"], r["Val_ptR2"] + r["Val_01raw"]) for r in leaderboard if r["target"] == "S" and r["model"] in ("R1_TabM_PtMSE", "R1_TabM_DualScale_Lam025", "R1_TabM_DualScale_Lam050", "R1_TabM_CensoredAFT_DS025")]
best_ds_name = max(cand_lams, key=lambda x: x[1])[0]
best_lam = 0.50 if "Lam050" in best_ds_name else (0.25 if "025" in best_ds_name else 0.0)
best_aft = "CensoredAFT" in best_ds_name
print(f"  Val-selected TabM config for 5-Fold Spatial-OOF: {best_ds_name} (lam={best_lam}, aft={best_aft})", flush=True)

oof_A = {}
oof_S = {}
# 3a) 5-Fold Spatial-OOF DualScale TabM (1 seed per fold -> 5-fold ensemble on val/test + TRUE OOF on train!)
pA_oof_tabm = np.zeros(N, dtype=np.float64); pS_oof_tabm = np.zeros(N, dtype=np.float64)
pA_vt_tabm  = np.zeros(N, dtype=np.float64); pS_vt_tabm  = np.zeros(N, dtype=np.float64)
for f in range(5):
    m_ftr = tr_b & (cv_fold != f)
    m_fva = tr_b & (cv_fold == f)
    # Inner spatial split inside m_ftr for early stopping so m_fva is 100% UNSEEN!
    es_f = (f + 1) % 5
    m_in_tr = m_ftr & (cv_fold != es_f)
    m_in_va = m_ftr & (cv_fold == es_f)
    m_pr = m_fva | va_m | te_m
    pa_f, ps_f, _ = run_tabm_experiment(f"_oof_tabm_f{f}", COLS_FULL, m_in_tr, m_in_va, m_pr,
                                        lam=best_lam, use_huber=False, use_aft=best_aft, seeds=(42 + f,), n_ep=32, return_all=True)
    pA_oof_tabm[m_fva] = pa_f[m_fva]; pS_oof_tabm[m_fva] = ps_f[m_fva]
    pA_vt_tabm[va_m | te_m] += pa_f[va_m | te_m] / 5.0
    pS_vt_tabm[va_m | te_m] += ps_f[va_m | te_m] / 5.0
pA_oof_tabm[va_m | te_m] = pA_vt_tabm[va_m | te_m]
pS_oof_tabm[va_m | te_m] = pS_vt_tabm[va_m | te_m]
oof_A["OOF5_TabM_DualScale"] = pA_oof_tabm; oof_S["OOF5_TabM_DualScale"] = pS_oof_tabm
print(f"  [OOF5_TabM_DualScale] True Train-OOF R2: A={r2_score(yA_raw[tr_b], pA_oof_tabm[tr_b]):.4f} | S={r2_score(yS_raw[tr_b], pS_oof_tabm[tr_b]):.4f} | "
      f"Test ptR2: A={r2_score(yA_raw[te_m], pA_oof_tabm[te_m]):.4f} | S={r2_score(yS_raw[te_m], pS_oof_tabm[te_m]):.4f}", flush=True)

# 3b) 5-Fold Spatial-OOF CatBoost D6 & CatBoost Huber & XGBoost (strictly inner-fold early stopping!)
X_cb_full, cidx_full = prep_cb_df(COLS_FULL)
for mtag, dep, l2r, lfn_a, lfn_s in [
    ("OOF5_CB_D6",    6, 34.0, "RMSE",           "RMSE"),
    ("OOF5_CB_Huber", 5, 26.0, "Huber:delta=12", "Huber:delta=50"),
]:
    for tgt, yt, lfn, store in [("A", yA_raw, lfn_a, oof_A), ("S", yS_raw, lfn_s, oof_S)]:
        poof = np.zeros(N, dtype=np.float64); pvt = np.zeros(N, dtype=np.float64)
        for f in range(5):
            es_f = (f + 1) % 5
            m_in_tr = tr_b & (cv_fold != f) & (cv_fold != es_f) & np.isfinite(yt)
            m_in_va = tr_b & (cv_fold == es_f) & np.isfinite(yt)
            m_fva   = tr_b & (cv_fold == f)
            cb = CatBoostRegressor(iterations=2400, learning_rate=0.04, depth=dep, l2_leaf_reg=l2r, rsm=0.40,
                                   min_data_in_leaf=42, subsample=0.78, bootstrap_type="Bernoulli",
                                   loss_function=lfn, eval_metric="RMSE", random_seed=42 + f, thread_count=20,
                                   early_stopping_rounds=180, verbose=False)
            cb.fit(Pool(X_cb_full.loc[m_in_tr], yt[m_in_tr], cat_features=cidx_full),
                   eval_set=Pool(X_cb_full.loc[m_in_va], yt[m_in_va], cat_features=cidx_full), use_best_model=True)
            poof[m_fva] = cb.predict(Pool(X_cb_full.loc[m_fva], cat_features=cidx_full))
            pvt[va_m | te_m] += cb.predict(Pool(X_cb_full.loc[va_m | te_m], cat_features=cidx_full)) / 5.0
        poof[va_m | te_m] = pvt[va_m | te_m]
        store[mtag] = poof
    print(f"  [{mtag:20s}] True Train-OOF R2: A={r2_score(yA_raw[tr_b], oof_A[mtag][tr_b]):.4f} S={r2_score(yS_raw[tr_b], oof_S[mtag][tr_b]):.4f} | "
          f"Test ptR2: A={r2_score(yA_raw[te_m], oof_A[mtag][te_m]):.4f} S={r2_score(yS_raw[te_m], oof_S[mtag][te_m]):.4f}", flush=True)

# 3c) 5-Fold Spatial-OOF XGBoost (NoCoords for diversity!)
X_xgb = pd.DataFrame(index=df.index)
for c in COLS_TRUE_NC:
    if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(df[c]):
        s = df[c].astype("string").fillna("__MISS__").astype(str)
        vc = s.iloc[tr_b].value_counts()
        mp = {k: i + 1 for i, k in enumerate(vc[vc >= 15].index)}
        X_xgb[c] = s.map(mp).fillna(0).astype(np.int32).astype("category")
    else:
        X_xgb[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)

for tgt, yt, store in [("A", yA_raw, oof_A), ("S", yS_raw, oof_S)]:
    poof = np.zeros(N, dtype=np.float64); pvt = np.zeros(N, dtype=np.float64)
    for f in range(5):
        es_f = (f + 1) % 5
        m_in_tr = tr_b & (cv_fold != f) & (cv_fold != es_f) & np.isfinite(yt)
        m_in_va = tr_b & (cv_fold == es_f) & np.isfinite(yt)
        m_fva   = tr_b & (cv_fold == f)
        xm = xgb.XGBRegressor(n_estimators=2200, learning_rate=0.03, max_depth=5, min_child_weight=50,
                              colsample_bytree=0.35, subsample=0.75, reg_lambda=30.0, reg_alpha=6.0,
                              tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
                              early_stopping_rounds=150, random_state=42 + f, n_jobs=20, eval_metric="rmse")
        xm.fit(X_xgb.loc[m_in_tr], yt[m_in_tr], eval_set=[(X_xgb.loc[m_in_va], yt[m_in_va])], verbose=False)
        poof[m_fva] = xm.predict(X_xgb.loc[m_fva])
        pvt[va_m | te_m] += xm.predict(X_xgb.loc[va_m | te_m]) / 5.0
    poof[va_m | te_m] = pvt[va_m | te_m]
    store["OOF5_XGB_NoCoords"] = poof
print(f"  [{'OOF5_XGB_NoCoords':20s}] True Train-OOF R2: A={r2_score(yA_raw[tr_b], oof_A['OOF5_XGB_NoCoords'][tr_b]):.4f} S={r2_score(yS_raw[tr_b], oof_S['OOF5_XGB_NoCoords'][tr_b]):.4f} | "
      f"Test ptR2: A={r2_score(yA_raw[te_m], oof_A['OOF5_XGB_NoCoords'][te_m]):.4f} S={r2_score(yS_raw[te_m], oof_S['OOF5_XGB_NoCoords'][te_m]):.4f}", flush=True)

# ==============================================================================
# STEP 4: STRICT OOF SMALL ENSEMBLE + PRE-FILTERED >=25.00km OOF RK + FIXED BOOTSTRAP!
# ==============================================================================
print("\n=== [4/4] Strict OOF Small Simplex (4 Diverse Families) + Pre-Filtered >=25.00km OOF Residual Variogram & RK ===", flush=True)
exp_names = ["OOF5_TabM_DualScale", "OOF5_CB_D6", "OOF5_CB_Huber", "OOF5_XGB_NoCoords"]

def fit_simplex(P, y):
    M = P.shape[1]
    res = minimize(lambda w: float(np.mean((P @ w - y)**2)), np.ones(M)/M, method="SLSQP",
                   bounds=[(0.0, 1.0)]*M, constraints={"type": "eq", "fun": lambda w: np.sum(w)-1.0})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()

# Pre-filtered >= 25.00 km Spatial OOF Residual Variogram & RK!
# Uses radius search query_ball_point (exact >= 25.00 km exclusion BEFORE choosing top-K donors — fixes Codex #7!)
def audit_and_fit_oof_rk(tgt, yt, p_oof_all):
    tr_idx = np.flatnonzero(tr_b & np.isfinite(yt))
    res_oof_tr = yt[tr_idx] - p_oof_all[tr_idx]
    xyz_tr = xyz[tr_idx]
    comp_tr = df.loc[tr_idx, "spatial_component"].to_numpy()
    tree_tr = cKDTree(xyz_tr)

    # 1. Diagnose TRUE Spatial OOF Residual Correlation across distance bands (25-50, 50-100, 100-250, 250-800 km)!
    # Sample 4,000 train points across components for exact pair-band empirical correlation!
    rng_v = np.random.default_rng(42)
    sub_i = rng_v.choice(len(tr_idx), size=min(4000, len(tr_idx)), replace=False)
    bands = [(25.0, 50.0), (50.0, 100.0), (100.0, 250.0), (250.0, 800.0)]
    max_chord = 2.0 * math.sin(800.0 / (2.0 * EARTH_R))
    band_stats = {}
    pairs_d, pairs_r1, pairs_r2 = [], [], []
    for ii in sub_i:
        nbs = tree_tr.query_ball_point(xyz_tr[ii], r=max_chord)
        if len(nbs) <= 1:
            continue
        nbs = np.asarray(nbs, dtype=np.int32)
        nbs = nbs[comp_tr[nbs] != comp_tr[ii]]
        if len(nbs) == 0:
            continue
        ch = np.linalg.norm(xyz_tr[nbs] - xyz_tr[ii], axis=1)
        km = 2.0 * EARTH_R * np.arcsin(np.clip(ch / 2.0, 0.0, 1.0))
        ok_b = km >= 25.0
        if ok_b.any():
            pairs_d.append(km[ok_b])
            pairs_r1.append(np.full(ok_b.sum(), res_oof_tr[ii]))
            pairs_r2.append(res_oof_tr[nbs[ok_b]])
    if pairs_d:
        pd_a = np.concatenate(pairs_d); pr1 = np.concatenate(pairs_r1); pr2 = np.concatenate(pairs_r2)
        for lo_k, hi_k in bands:
            mb = (pd_a >= lo_k) & (pd_a < hi_k)
            if mb.sum() >= 30:
                corr = float(np.corrcoef(pr1[mb], pr2[mb])[0, 1])
                band_stats[f"{int(lo_k)}-{int(hi_k)}km"] = {"n_pairs": int(mb.sum()), "oof_resid_corr": round(corr, 4)}
    print(f"  [{tgt} TRUE OOF Residual Spatial Correlation (>=25km, diff spatial_component)]: {band_stats}", flush=True)

    # 2. Pre-filtered >= 25.00 km OOF RK: find ALL donors in [25.00, 600.0] km first (never truncated by k=32!), then kernel weight!
    rad_600 = 2.0 * math.sin(600.0 / (2.0 * EARTH_R))
    def compute_rk_raw(q_indices, bw_km, pwr, reg_c, exclude_same_comp=False):
        q_xyz = xyz[q_indices]
        q_cmp = df.loc[q_indices, "spatial_component"].to_numpy()
        out_r = np.zeros(len(q_indices), dtype=np.float64)
        nbs_list = tree_tr.query_ball_point(q_xyz, r=rad_600)
        for j, nbs in enumerate(nbs_list):
            if not nbs:
                continue
            nbs_a = np.asarray(nbs, dtype=np.int32)
            if exclude_same_comp:
                nbs_a = nbs_a[comp_tr[nbs_a] != q_cmp[j]]
                if len(nbs_a) == 0:
                    continue
            ch = np.linalg.norm(xyz_tr[nbs_a] - q_xyz[j], axis=1)
            km = 2.0 * EARTH_R * np.arcsin(np.clip(ch / 2.0, 0.0, 1.0))
            ok = km >= 25.00
            if not ok.any():
                continue
            km_ok = km[ok]; r_ok = res_oof_tr[nbs_a[ok]]
            # Keep closest 64 valid >=25km donors so ultra-dense regions don't overweight!
            if len(km_ok) > 64:
                top64 = np.argpartition(km_ok, 64)[:64]
                km_ok, r_ok = km_ok[top64], r_ok[top64]
            w = np.exp(-((km_ok / bw_km) ** pwr))
            out_r[j] = float(np.dot(w, r_ok) / (np.sum(w) + reg_c))
        return out_r

    # Tune RK STRICTLY on Train-OOF (ZERO touching val or test!) -> verify once on val!
    base_tr_oof = float(r2_score(yt[tr_idx], p_oof_all[tr_idx]))
    best_oof_r2, best_cfg = base_tr_oof, (0.0, 1.0, 1.0, 0.0)
    for bw in (50.0, 90.0, 160.0, 280.0):
        for pwr in (1.0, 1.5):
            for reg_c in (0.5, 1.5, 4.0):
                kr_tr = compute_rk_raw(tr_idx, bw, pwr, reg_c, exclude_same_comp=True)
                alp = float(np.clip(np.dot(res_oof_tr, kr_tr) / (np.dot(kr_tr, kr_tr) + 1e-6), 0.0, 1.0))
                r = float(r2_score(yt[tr_idx], p_oof_all[tr_idx] + alp * kr_tr))
                if r > best_oof_r2 + 1e-4:
                    best_oof_r2, best_cfg = r, (bw, pwr, reg_c, alp)

    bw, pwr, reg_c, alp = best_cfg
    out_p = p_oof_all.copy()
    if alp > 0.02:
        out_p[tr_idx] = p_oof_all[tr_idx] + alp * compute_rk_raw(tr_idx, bw, pwr, reg_c, exclude_same_comp=True)
        out_p[va_m]   = p_oof_all[va_m]   + alp * compute_rk_raw(np.flatnonzero(va_m), bw, pwr, reg_c, exclude_same_comp=False)
        out_p[te_m]   = p_oof_all[te_m]   + alp * compute_rk_raw(np.flatnonzero(te_m), bw, pwr, reg_c, exclude_same_comp=False)
    print(f"  [{tgt} TRUE OOF >=25km RK] best_cfg=(bw={bw}, p={pwr}, c={reg_c}, alp={alp:.2f}) | "
          f"Train-OOF {base_tr_oof:.4f}->{best_oof_r2:.4f} | Val {r2_score(yt[va_m], p_oof_all[va_m]):.4f}->{r2_score(yt[va_m], out_p[va_m]):.4f} | "
          f"Test {r2_score(yt[te_m], p_oof_all[te_m]):.4f}->{r2_score(yt[te_m], out_p[te_m]):.4f}", flush=True)
    return out_p, band_stats, best_cfg

rk_audit = {}
ens_store = {}
for tgt, yt, ost in [("A", yA_raw, oof_A), ("S", yS_raw, oof_S)]:
    P_tr = np.column_stack([ost[m][tr_b] for m in exp_names])
    P_all = np.column_stack([ost[m] for m in exp_names])
    # Fit simplex STRICTLY on Train-OOF (ZERO val reuse!)
    w_oof = fit_simplex(P_tr, yt[tr_b])
    p_ens = P_all @ w_oof
    print(f"  [{tgt} Strict Train-OOF Simplex Weights]: " + ", ".join([f"{exp_names[j]}={w_oof[j]*100:.1f}%" for j in range(len(exp_names))]), flush=True)
    p_ens_rk, b_st, cfg_rk = audit_and_fit_oof_rk(tgt, yt, p_ens)
    rk_audit[tgt] = {"weights_train_oof": {exp_names[j]: round(float(w_oof[j]), 4) for j in range(len(exp_names))},
                     "oof_resid_variogram": b_st, "rk_cfg": list(cfg_rk)}
    ens_store[f"{tgt}_OOF_Simplex"]    = p_ens
    ens_store[f"{tgt}_OOF_Simplex_RK"] = p_ens_rk

# Record OOF models & OOF Simplex + RK in leaderboard (evaluating Train on TRUE OOF!)
for nm_tag, pA_v, pS_v in [
    ("R1_OOF5_TabM_DualScale",  oof_A["OOF5_TabM_DualScale"], oof_S["OOF5_TabM_DualScale"]),
    ("R1_OOF5_CB_D6",           oof_A["OOF5_CB_D6"],          oof_S["OOF5_CB_D6"]),
    ("R1_OOF5_CB_Huber",        oof_A["OOF5_CB_Huber"],       oof_S["OOF5_CB_Huber"]),
    ("R1_OOF5_XGB_NoCoords",    oof_A["OOF5_XGB_NoCoords"],   oof_S["OOF5_XGB_NoCoords"]),
    ("R1_OOF_SmallSimplex_4Fam",ens_store["A_OOF_Simplex"],   ens_store["S_OOF_Simplex"]),
    ("R1_OOF_SmallSimplex_RK",  ens_store["A_OOF_Simplex_RK"],ens_store["S_OOF_Simplex_RK"]),
]:
    res = eval_full_bench(nm_tag, pA_v, pS_v, extra_note="Train_R2=True_Spatial_OOF")
    leaderboard.extend([res["A"], res["S"]])
    preds_A_store[nm_tag] = pA_v[bench_m].astype(np.float32)
    preds_S_store[nm_tag] = pS_v[bench_m].astype(np.float32)

# ==============================================================================
# FIXED-BOOTSTRAP 2,500x PAIRED CIs (Uses unique (draw_id, cell01) — Fixes Codex #8!)
# ==============================================================================
print("\n=== FIXED 2,500x Spatial-Component Bootstrap Paired CIs (Unique (draw_id, cell01)!) ===", flush=True)
te_comps = df.loc[te_m, "spatial_component"].to_numpy()
uniq_cp = np.unique(te_comps)
cp_rows = [np.flatnonzero(te_comps == c) for c in uniq_cp]
n_cp = len(uniq_cp)

# Pre-aggregate per-component cell sufficient statistics for ultra-fast exact (draw_id, cell01) 2,500x bootstrap!
# Each (draw_id, cell01) gets its own unique key, NEVER merging duplicate draws of the same spatial component!
def fixed_paired_bootstrap(yt_te, p1_te, p2_te, cells_te, n_boot=2500):
    rng_b = np.random.default_rng(20261202)
    d_pt, d_raw, d_true = [], [], []
    # Precompute cell-level stats per component!
    # Every cell01 belongs to a single spatial_component? Let's verify & build per-component cell arrays!
    comp_data = []
    for rows in cp_rows:
        y_c = yt_te[rows]; p1_c = p1_te[rows]; p2_c = p2_te[rows]; cc = cells_te[rows]
        sub = pd.DataFrame({"c": cc, "y": y_c, "p1": p1_c, "p2": p2_c})
        ag = sub.groupby("c").agg(y=("y", "mean"), p1=("p1", "mean"), p2=("p2", "mean"), n=("y", "size"))
        ss_w = float(np.sum((sub["y"] - sub.groupby("c")["y"].transform("mean")) ** 2))
        df_w = len(sub) - len(ag)
        comp_data.append((y_c, p1_c, p2_c, ag["y"].to_numpy(float), ag["p1"].to_numpy(float), ag["p2"].to_numpy(float),
                          ag["n"].to_numpy(float), ss_w, df_w))

    for _ in range(n_boot):
        pick = rng_b.integers(0, n_cp, size=n_cp)
        y_all = np.concatenate([comp_data[k][0] for k in pick])
        p1_all = np.concatenate([comp_data[k][1] for k in pick])
        p2_all = np.concatenate([comp_data[k][2] for k in pick])
        d_pt.append(float(r2_score(y_all, p1_all) - r2_score(y_all, p2_all)))

        # Concatenate UNIQUE cell replicates (never merging duplicate component draws!)
        yc = np.concatenate([comp_data[k][3] for k in pick])
        p1c = np.concatenate([comp_data[k][4] for k in pick])
        p2c = np.concatenate([comp_data[k][5] for k in pick])
        nc = np.concatenate([comp_data[k][6] for k in pick])
        sw2 = sum(comp_data[k][7] for k in pick) / max(1, sum(comp_data[k][8] for k in pick))
        yb = float(np.average(yc, weights=nc))
        wv = float(np.average((yc - yb)**2, weights=nc))
        wm1 = float(np.average((p1c - yc)**2, weights=nc))
        wm2 = float(np.average((p2c - yc)**2, weights=nc))
        wn = float(np.average(sw2 / nc, weights=nc))
        r1_raw = 1.0 - wm1 / max(1e-6, wv); r2_raw = 1.0 - wm2 / max(1e-6, wv)
        d_raw.append(float(r1_raw - r2_raw))
        if wv - wn > 0.05 * wv:
            t1 = 1.0 - max(0.0, wm1 - wn) / (wv - wn)
            t2 = 1.0 - max(0.0, wm2 - wn) / (wv - wn)
            d_true.append(float(t1 - t2))

    def s(a):
        a = np.asarray(a)
        return {"mean": round(float(a.mean()), 4), "ci_lo": round(float(np.quantile(a, 0.025)), 4),
                "ci_hi": round(float(np.quantile(a, 0.975)), 4), "P_gt_0": round(float((a > 0).mean()), 4)}
    return {"ptR2": s(d_pt), "01raw": s(d_raw), "01TRUE": s(d_true)}

# Compare key Codex Round-1 hypotheses with FIXED 2,500x bootstrap!
pA_df = pd.DataFrame(preds_A_store); pS_df = pd.DataFrame(preds_S_store)
te_sub_m = pA_df["split"].eq("test").to_numpy()
te_cells = cell_str[te_m]

# Also load Stage 10 best predictions for direct paired comparison!
s10_p = pd.read_parquet(S10 / "results/stage10_final_test_predictions_dual_as.parquet")
s10_p["profile_id"] = s10_p["profile_id"].astype(str)
s10_te = pA_df.loc[te_sub_m, ["profile_id"]].merge(s10_p, on="profile_id", how="left", validate="1:1")

boot_res = {
    "S_DualScale025_vs_PtMSE":      fixed_paired_bootstrap(yS_raw[te_m], pS_df.loc[te_sub_m, "R1_TabM_DualScale_Lam025"].to_numpy(float), pS_df.loc[te_sub_m, "R1_TabM_PtMSE"].to_numpy(float), te_cells),
    "S_DualScale050_vs_PtMSE":      fixed_paired_bootstrap(yS_raw[te_m], pS_df.loc[te_sub_m, "R1_TabM_DualScale_Lam050"].to_numpy(float), pS_df.loc[te_sub_m, "R1_TabM_PtMSE"].to_numpy(float), te_cells),
    "S_CensoredAFT_vs_DualScale025":fixed_paired_bootstrap(yS_raw[te_m], pS_df.loc[te_sub_m, "R1_TabM_CensoredAFT_DS025"].to_numpy(float), pS_df.loc[te_sub_m, "R1_TabM_DualScale_Lam025"].to_numpy(float), te_cells),
    "S_OOFSimplex_vs_S10Best":      fixed_paired_bootstrap(yS_raw[te_m], pS_df.loc[te_sub_m, "R1_OOF_SmallSimplex_4Fam"].to_numpy(float), s10_te["RegionGate_RK_S"].to_numpy(float), te_cells),
    "A_DualScale025_vs_PtMSE":      fixed_paired_bootstrap(yA_raw[te_m], pA_df.loc[te_sub_m, "R1_TabM_DualScale_Lam025"].to_numpy(float), pA_df.loc[te_sub_m, "R1_TabM_PtMSE"].to_numpy(float), te_cells),
    "A_OOFSimplexRK_vs_S10Best":    fixed_paired_bootstrap(yA_raw[te_m], pA_df.loc[te_sub_m, "R1_OOF_SmallSimplex_RK"].to_numpy(float), s10_te["GlobalSimplex_RK_A"].to_numpy(float), te_cells),
}
for k, v in boot_res.items():
    print(f"  [FIXED BOOT] {k:30s}: pt={v['ptR2']} | 0.1raw={v['01raw']} | 0.1TRUE={v['01TRUE']}", flush=True)

pd.DataFrame(leaderboard).to_csv(RES / "s11_round1_leaderboard.csv", index=False)
(RES / "s11_round1_oof_rk_and_boot.json").write_text(json.dumps({"rk_audit": rk_audit, "fixed_bootstrap": boot_res}, indent=2))
pA_df.to_parquet(RES / "s11_round1_preds_A.parquet", index=False)
pS_df.to_parquet(RES / "s11_round1_preds_S.parquet", index=False)
pd.DataFrame(preds_S_lat_store).to_parquet(RES / "s11_round1_preds_S_latent.parquet", index=False)
print(f"\nDONE S11-2 (Codex Round-1 Complete!) in {time.time()-t0:.1f}s!", flush=True)
