"""
Stage 11 Round 2 (Codex GPT-6.2-Astra xhigh Pre-Registered RTX 5090 Suite) — Step 3C (~13 min):
COMPLETE PAIRED EXECUTION OF H0, H1, C1, B1, B2, B3, T1, PURITY, ±RK & 2,500x SINGLE-BLOCK BOOTSTRAP!
====================================================================================================
Implements EVERY Codex Round-2 requirement strictly:
  - 4 Automated Regression Unit Tests at startup (K=32 invariance, outer-fold label invariance, LC QA, single-block cell01)
  - Exact >=25.00 km float64 outer folds (s11r2_cv5_25km, 0.000% <25km!)
  - Strictly nested outer->inner Clean Extra-31k Teacher (symmetric C(5,2)=10 pairs, >=25.00km excluded from BOTH F & g!)
  - Strictly nested outer->inner Clean 2D 0.1° Patch CNN (NO geo3, NO 6-dim embeddings, explicit has_dem/has_wc/has_patch
    masks, benchmark-train only, fixed 18 epochs Cosine, ZERO early stopping on receiving fold!)
  - Unified 32-epoch Cosine single final checkpoint, 3 seeds (42, 137, 2026), exact FP32 DualScale-Huber loss:
        L_t = (1 - lam_t) * Huber_1.6(e_itk) + lam_t * 0.5 * sum_c n_ct * e_bar_ctk^2 / (N_t * K)
  - Full paired queue:
        H0 (PtHuber) -> H1 (DualScale-Huber lamA=.25, lamS=.10) -> C1 (H1 + Nested 2D CNN)
        + BridgeS9 (H0_BridgeS9, H1_BridgeS9, C1_BridgeS9) for exact apples-to-apples R1/Stage10 bridge
        + B1 (S_RegimeMoE + equal-param ungated control)
        + B2 (S_BoundedHazard 25-bin + p_250: Detach verify + Joint 0.03)
        + B3 (Fixed /K LogNormal AFT control)
        + T1 (NoTeacher vs RawNestedTeacher vs FoldCalibratedTeacher+ECDF)
        + Clean Purity Controls (PureExogenous, GlobalUniform, TrueNoCoords)
  - Strictly nested [25, 600] km pre-filtered spatial RK (±RK on Fold80 + D-full->F transfer audit + per-continent diagnostics!)
  - Fixed single-block (draw_id, cell01) 2,500x paired bootstrap CIs + complete sensitivity suite!
"""
from pathlib import Path
import copy
import json
import math
import random
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, brier_score_loss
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
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"
RES.mkdir(parents=True, exist_ok=True)

print(f"[S11-R2-3C] Starting Codex Round-2 Pre-Registered RTX 5090 Suite on {DEV}...", flush=True)
df = pd.read_parquet(OUT / "s11_r2_master.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_r2_horizon_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
tracks = json.loads((OUT / "s11_r2_lineage_and_tracks.json").read_text())
EXPLICIT_CATS = set(tracks["explicit_cats"])
QUARANTINED = set(tracks["quarantined_cols"])
COORD_COLS = {"latitude", "longitude", "coord_x", "coord_y", "coord_z"}
N = len(df)

# Align upgraded sidecar 1:1 (strictly training loss & offline audit ONLY — NEVER features!)
sc = df[["profile_id"]].merge(
    sc[["profile_id", "S_status_r2", "A_status_r2", "last_modern_bottom", "first_boundary_top",
        "gap_cm", "depth_resolution", "S_lower_cm", "S_upper_cm", "S_is_confirmed_exact",
        "S_is_confirmed_any", "S_is_right_censored", "S_is_capped_250"]],
    on="profile_id", how="left", validate="1:1",
)

tr_b   = df["split"].eq("train").to_numpy()
tr_ex  = df["split"].isin(["train_extra_wosis", "train_extra_kssl"]).to_numpy()
va_m   = df["split"].eq("val").to_numpy()
te_m   = df["split"].eq("test").to_numpy()
bench_m = tr_b | va_m | te_m

yA_raw = df["A_cm"].to_numpy(np.float64)
yS_raw = df["S_solum_cm"].to_numpy(np.float64)
cv5    = df["s11r2_cv5_25km"].to_numpy(int)  # EXACT >=25.00km spatial folds on train!
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
p_ap_all = np.clip(df["oob_p_ap_filled"].fillna(0.25).to_numpy(np.float32), 0.0, 1.0)

cell_str = df["cell01"].astype(str).to_numpy()
_, cell_int = np.unique(cell_str, return_inverse=True)

la_r = np.radians(df["latitude"].to_numpy(np.float64))
lo_r = np.radians(df["longitude"].to_numpy(np.float64))
xyz = np.column_stack([np.cos(la_r)*np.cos(lo_r), np.cos(la_r)*np.sin(lo_r), np.sin(la_r)])

aux_cont_raw = [
    df["S_B_thk_cm"].to_numpy(np.float64),
    df["S_E_thk_cm"].to_numpy(np.float64),
    df["S_CR_top_cm"].to_numpy(np.float64),
]
aux_bin_hasE = df["S_has_E"].to_numpy(np.float64)

# ==============================================================================
# EXACT LOSS FUNCTIONS (FP32, K-INVARIANT, CODEX ROUND-2 SPEC!)
# ==============================================================================
def dual_scale_huber_loss(pred_bk, y_b, m_b, cid_b, lam=0.0):
    """
    Exact Codex Round-2 DualScale-Huber Loss in FP32:
      L_t = (1-lam) * sum_{i,k} H_1.6(e_itk) / (N_t * K)
          + lam     * sum_{c,k} n_ct * 0.5 * e_bar_ctk^2 / (N_t * K)
    """
    pred = pred_bk.float()
    y = y_b.float()[:, None]
    m = m_b.float()
    N_t = m.sum().clamp(min=1.0)
    K = float(pred.shape[1])
    h_pt = F.huber_loss(pred, y.expand_as(pred), delta=1.6, reduction="none") * m[:, None]
    l_pt = h_pt.sum() / (N_t * K)
    if lam <= 0.0:
        return l_pt
    _, inv = torch.unique(cid_b, return_inverse=True)
    n_c_uniq = int(inv.max().item()) + 1
    err = (pred - y) * m[:, None]
    c_sum = torch.zeros((n_c_uniq, pred.shape[1]), device=pred.device, dtype=torch.float32)
    c_sum.index_add_(0, inv, err)
    c_cnt = torch.zeros(n_c_uniq, device=pred.device, dtype=torch.float32)
    c_cnt.index_add_(0, inv, m)
    valid_c = c_cnt > 0.5
    # Exact half-squared cell mean matching Huber small-error curvature!
    l_cell = (0.5 * c_sum[valid_c].pow(2) / c_cnt[valid_c, None]).sum() / (N_t * K)
    return (1.0 - lam) * l_pt + lam * l_cell

def lognormal_aft_loss_fixed(mu_bk, log_sig_bk, log_y_b, is_conf_b, is_rc_b):
    """Fixed /K Log-Normal AFT NLL (fixes Round-1's 32x reduction bug!)."""
    mu = mu_bk.float()
    lsig = log_sig_bk.float().clamp(-2.5, 1.5)
    sig = torch.exp(lsig)
    z = (log_y_b.float()[:, None] - mu) / sig
    nll_ex = 0.5 * z.pow(2) + lsig
    # Stable right-censored survival NLL without gradient-killing clip at [-6, 6]
    nll_rc = -torch.special.log_ndtr(-z.clamp(-25.0, 25.0))
    w_ex = is_conf_b.float()[:, None]
    w_rc = is_rc_b.float()[:, None]
    K = float(mu.shape[1])
    denom = ((w_ex + w_rc).sum().clamp(min=1.0)) * K
    return ((nll_ex * w_ex) + (nll_rc * w_rc)).sum() / denom

# Discrete Bounded Hazard Survival Loss (Codex Section 2b: 25 bins [1,10), [10,20), ..., [240,250) + point mass p_250!)
BIN_EDGES = np.array([1.0] + [float(x) for x in range(10, 260, 10)], dtype=np.float32)  # len=26 -> 25 bins!
BIN_MIDS  = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])  # len=25
BIN_WIDTHS = BIN_EDGES[1:] - BIN_EDGES[:-1]         # [9, 10, 10, ..., 10]
BIN_MIDS_GPU = torch.from_numpy(BIN_MIDS).to(DEV)

def precompute_bounded_hazard_targets(sc_df):
    """
    Precomputes exact event probability weights w_event (N, 26) for every profile:
      - bins 0..24 cover [1,10), [10,20), ..., [240,250) with uniform within-bin mass
      - bin 25 is exact point mass p_250 for D = min(D_modern, 250) == 250!
    Then for ANY profile (confirmed_continuous, confirmed_interval, right_censored, capped_250),
    its exact survival/interval likelihood is simply: -log(sum_{j=0..25} w_event[i, j] * p_j)!!
    """
    n = len(sc_df)
    W = np.zeros((n, 26), dtype=np.float32)
    valid = np.zeros(n, dtype=np.float32)

    st = sc_df["S_status_r2"].to_numpy()
    lo = sc_df["S_lower_cm"].to_numpy(np.float64)
    hi = sc_df["S_upper_cm"].to_numpy(np.float64)
    res = sc_df["depth_resolution"].fillna(1.0).to_numpy(np.float64)

    for i in range(n):
        s = st[i]
        if s == "capped_250":
            W[i, 25] = 1.0
            valid[i] = 1.0
        elif s == "right_censored":
            L = float(np.clip(lo[i], 1.0, 250.0)) if np.isfinite(lo[i]) else np.nan
            if not np.isfinite(L):
                continue
            if L >= 250.0:
                W[i, 25] = 1.0
            else:
                # Uniform remaining fraction in bin containing L + 1.0 for all bins above + 1.0 for point mass p_250
                for b in range(25):
                    e0, e1 = BIN_EDGES[b], BIN_EDGES[b + 1]
                    if e1 <= L:
                        W[i, b] = 0.0
                    elif e0 >= L:
                        W[i, b] = 1.0
                    else:
                        W[i, b] = (e1 - L) / (e1 - e0)
                W[i, 25] = 1.0
            valid[i] = 1.0
        elif s in ("confirmed_continuous", "confirmed_interval"):
            L = float(np.clip(lo[i], 1.0, 249.9)) if np.isfinite(lo[i]) else np.nan
            U = float(np.clip(hi[i], L, 250.0)) if np.isfinite(hi[i]) else L
            if not np.isfinite(L):
                continue
            if s == "confirmed_continuous" or U - L < 1e-3:
                half_r = max(0.5, 0.5 * min(res[i], 5.0))
                a, b_end = max(1.0, L - half_r), min(250.0, L + half_r)
            else:
                a, b_end = L, min(250.0, U)
            for b in range(25):
                e0, e1 = BIN_EDGES[b], BIN_EDGES[b + 1]
                ov = max(0.0, min(b_end, e1) - max(a, e0))
                if ov > 0:
                    W[i, b] = ov / (e1 - e0)
            if W[i, :25].sum() <= 0:
                # Fallback to bin containing L
                b_idx = int(np.clip(np.searchsorted(BIN_EDGES, L, side="right") - 1, 0, 24))
                W[i, b_idx] = 1.0
            valid[i] = 1.0
        # unknown / confirmed_buried skipped in survival head (kept in frozen S head!)
    return W, valid

def bounded_hazard_loss(logits_bk25, W_b26, valid_b):
    """
    Exact FP32 Discrete Bounded Survival NLL using logsigmoid & logsumexp, reduced by (N_valid * K)!
      logits_bk25: (B, K, 25) hazard logits
      W_b26      : (B, 26) event weights (exact interval, right-censored remainder, or p_250!)
    """
    h_log = F.logsigmoid(logits_bk25.float())        # log(h_b)
    s_log = F.logsigmoid(-logits_bk25.float())       # log(1 - h_b)
    # Cumulative log survival BEFORE bin b: sum_{j < b} log(1 - h_j)
    zero_pad = torch.zeros_like(s_log[..., :1])
    cum_s = torch.cumsum(s_log, dim=-1)
    log_s_before = torch.cat([zero_pad, cum_s[..., :-1]], dim=-1)
    log_p_bins = h_log + log_s_before                # (B, K, 25)
    log_p_250  = cum_s[..., -1:]                     # (B, K, 1)
    log_p = torch.cat([log_p_bins, log_p_250], dim=-1)  # (B, K, 26)

    W = W_b26.float()[:, None, :]                    # (B, 1, 26)
    # log(sum_j W_j * p_j) via stable logsumexp with -1e9 mask on zero weights
    log_w = torch.where(W > 0, torch.log(W.clamp(min=1e-12)), torch.full_like(W, -1e9))
    log_event_p = torch.logsumexp(log_p + log_w, dim=-1)  # (B, K)
    nll = -log_event_p * valid_b.float()[:, None]
    K = float(logits_bk25.shape[1])
    denom = valid_b.float().sum().clamp(min=1.0) * K
    return nll.sum() / denom

def bounded_hazard_expected_cm(logits_bk25):
    """Expected modern solum depth E[min(D_modern, 250)] in [1, 250] cm + p_250 probability."""
    h_log = F.logsigmoid(logits_bk25.float())
    s_log = F.logsigmoid(-logits_bk25.float())
    zero_pad = torch.zeros_like(s_log[..., :1])
    cum_s = torch.cumsum(s_log, dim=-1)
    log_p = torch.cat([h_log + torch.cat([zero_pad, cum_s[..., :-1]], dim=-1), cum_s[..., -1:]], dim=-1)
    p = torch.exp(log_p)  # (B, K, 26), sums to 1!
    mids_26 = torch.cat([BIN_MIDS_GPU, torch.tensor([250.0], device=logits_bk25.device)])
    exp_d = (p * mids_26[None, None, :]).sum(dim=-1).mean(dim=-1)  # (B,)
    p250  = p[..., 25].mean(dim=-1)
    return exp_d, p250, p.mean(dim=1)  # (B,), (B,), (B, 26)

# ==============================================================================
# PHASE 0: 4 AUTOMATED REGRESSION UNIT TESTS (Codex Section 4.4!)
# ==============================================================================
print("\n=== [PHASE 0] Running 4 Codex Round-2 Regression Unit Tests ===", flush=True)
# Test 1: K=1 vs K=32 member replication invariance for BOTH Fixed AFT AND Bounded Hazard!
torch.manual_seed(0)
t_mu1 = torch.tensor([[4.2], [4.6]], device=DEV)
t_ls1 = torch.tensor([[-0.5], [-0.3]], device=DEV)
t_ly  = torch.tensor([4.3, 4.5], device=DEV)
t_cf  = torch.tensor([1.0, 0.0], device=DEV)
t_rc  = torch.tensor([0.0, 1.0], device=DEV)
l_aft_1  = float(lognormal_aft_loss_fixed(t_mu1, t_ls1, t_ly, t_cf, t_rc))
l_aft_32 = float(lognormal_aft_loss_fixed(t_mu1.expand(2, 32), t_ls1.expand(2, 32), t_ly, t_cf, t_rc))
assert abs(l_aft_1 - l_aft_32) < 1e-5, f"AFT K-invariance failed: {l_aft_1} vs {l_aft_32}"

t_haz1 = torch.randn(2, 1, 25, device=DEV) - 2.0
t_W = torch.zeros(2, 26, device=DEV); t_W[0, 5] = 1.0; t_W[1, 10:] = 1.0; t_W[1, 9] = 0.4
t_val = torch.tensor([1.0, 1.0], device=DEV)
l_hz_1  = float(bounded_hazard_loss(t_haz1, t_W, t_val))
l_hz_32 = float(bounded_hazard_loss(t_haz1.expand(2, 32, 25), t_W, t_val))
assert abs(l_hz_1 - l_hz_32) < 1e-5, f"BoundedHazard K-invariance failed: {l_hz_1} vs {l_hz_32}"
ed_chk, p250_chk, p_chk = bounded_hazard_expected_cm(t_haz1)
assert float(ed_chk.min()) >= 1.0 and float(ed_chk.max()) <= 250.0 and abs(float(p_chk.sum(dim=-1).mean()) - 1.0) < 1e-5
print(f"  [UNIT TEST 1 PASS] K=1 vs K=32 invariance: AFT={l_aft_1:.5f}=={l_aft_32:.5f} | Hazard={l_hz_1:.5f}=={l_hz_32:.5f}", flush=True)

# Test 3: Categorical LC QA & zero quarantined columns
assert not (set(tracks["S11R2_Full_Clean"]) & QUARANTINED), "Quarantined LC col in S11R2_Full_Clean!"
# Test 4: Single-block cell01 bootstrap uniqueness
te_cell_nblk = pd.DataFrame({"c": cell_str[te_m], "b": boot_blk_te}).groupby("c")["b"].nunique()
assert int((te_cell_nblk > 1).sum()) == 0, "Test cell01 spans >1 bootstrap block!"
print(f"  [UNIT TEST 3 & 4 PASS] Zero quarantined LC cols & max_blocks_per_test_cell == 1 (blocks={int(boot_blk_te.max()+1)})!", flush=True)

# Precompute bounded hazard target tensors for all N rows
W_haz_all, V_haz_all = precompute_bounded_hazard_targets(sc)
W_haz_gpu = torch.from_numpy(W_haz_all).to(DEV)
V_haz_gpu = torch.from_numpy(V_haz_all).to(DEV)
S_log_all = np.log(np.clip(np.where(np.isfinite(sc["S_lower_cm"].to_numpy(float)), sc["S_lower_cm"].to_numpy(float), yS_raw), 1.0, 350.0)).astype(np.float32)
S_conf_all = sc["S_is_confirmed_exact"].to_numpy(np.float32)
S_rc_all   = (sc["S_is_right_censored"].to_numpy() | sc["S_is_capped_250"].to_numpy()).astype(np.float32)
S_log_gpu  = torch.from_numpy(S_log_all).to(DEV)
S_conf_gpu = torch.from_numpy(S_conf_all).to(DEV)
S_rc_gpu   = torch.from_numpy(S_rc_all).to(DEV)
# RegimeMoE binary supervision: ONLY on clear confirmed_continuous (0) vs right_censored (1)!
R_val_all = sc["S_status_r2"].isin(["confirmed_continuous", "right_censored"]).to_numpy(np.float32)
R_tgt_all = sc["S_status_r2"].eq("right_censored").to_numpy(np.float32)
R_val_gpu = torch.from_numpy(R_val_all).to(DEV)
R_tgt_gpu = torch.from_numpy(R_tgt_all).to(DEV)
CID_gpu   = torch.from_numpy(cell_int.astype(np.int64)).to(DEV)
PAP_gpu   = torch.from_numpy(p_ap_all).to(DEV)

# ==============================================================================
# EVALUATOR + FIXED SINGLE-BLOCK (draw_id, cell01) 2,500x PAIRED BOOTSTRAP!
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
    eq_w = float(1.0 - np.mean((pc - yc) ** 2) / max(1e-6, np.var(yc)))
    m2 = nc >= 2
    raw_n2 = float(1.0 - np.average((pc[m2]-yc[m2])**2, weights=nc[m2]) / max(1e-6, np.average((yc[m2]-np.average(yc[m2], weights=nc[m2]))**2, weights=nc[m2]))) if m2.sum() >= 20 else np.nan
    return raw_w, true_w, eq_w, raw_n2, wm

def paired_singleblock_bootstrap(y_true, p_a, p_b, cells, blocks, n_boot=2500, seed=2026):
    """
    EXACT single-block paired spatial bootstrap (Codex Section 4.2!):
      - Asserts every cell01 belongs to a single block.
      - Uses unique (draw_id, cell01) keys so duplicate drawn blocks NEVER merge cells!
      - Returns mean delta, 95% CI, P(delta>0), AND absolute 95% CI for p_a (challenger)!
    """
    ok = np.isfinite(y_true) & np.isfinite(p_a) & np.isfinite(p_b)
    yt, pa, pb, cc, bb = y_true[ok], p_a[ok], p_b[ok], cells[ok], blocks[ok]
    df_tmp = pd.DataFrame({"c": cc, "b": bb, "y": yt, "a": pa, "p": pb})
    assert int((df_tmp.groupby("c")["b"].nunique() > 1).sum()) == 0, "Cell spans >1 block!"

    # Pre-aggregate each block's sufficient statistics for ultra-fast EXACT 2,500x bootstrap!
    # Per cell: (block_id, n_c, y_c, a_c, b_c, ss_w_c) and per block: (n_b, sum_y, sum_y2, sum_errA2, sum_errB2)
    cell_agg = df_tmp.groupby("c", sort=False).agg(
        b=("b", "first"), n=("y", "size"), yc=("y", "mean"), ac=("a", "mean"), pc=("p", "mean")
    )
    # Within-cell sum of squares per cell
    yc_row = df_tmp.groupby("c")["y"].transform("mean").to_numpy()
    df_tmp["dw2"] = (df_tmp["y"].to_numpy() - yc_row) ** 2
    cell_agg["ssw"] = df_tmp.groupby("c")["dw2"].sum()

    uniq_b = np.sort(df_tmp["b"].unique())
    b_map = {v: i for i, v in enumerate(uniq_b)}
    B_num = len(uniq_b)

    # Pre-group point-level & cell-level arrays by block index 0..B_num-1
    pt_n = np.zeros(B_num); pt_sy = np.zeros(B_num); pt_sy2 = np.zeros(B_num)
    pt_ea = np.zeros(B_num); pt_eb = np.zeros(B_num)
    for bval, g in df_tmp.groupby("b", sort=False):
        bi = b_map[bval]
        yv, av, pv = g["y"].to_numpy(), g["a"].to_numpy(), g["p"].to_numpy()
        pt_n[bi] = len(yv); pt_sy[bi] = yv.sum(); pt_sy2[bi] = (yv**2).sum()
        pt_ea[bi] = ((yv - av)**2).sum(); pt_eb[bi] = ((yv - pv)**2).sum()

    c_nc = np.zeros(B_num); c_ncells = np.zeros(B_num); c_ssw = np.zeros(B_num)
    c_wy = np.zeros(B_num); c_wy2 = np.zeros(B_num)
    c_wma = np.zeros(B_num); c_wmb = np.zeros(B_num)
    for bval, g in cell_agg.groupby("b", sort=False):
        bi = b_map[bval]
        nc = g["n"].to_numpy(float); yc = g["yc"].to_numpy(float); ac = g["ac"].to_numpy(float); pc = g["pc"].to_numpy(float)
        c_nc[bi] = nc.sum(); c_ncells[bi] = len(nc); c_ssw[bi] = g["ssw"].sum()
        c_wy[bi] = (nc * yc).sum(); c_wy2[bi] = (nc * yc**2).sum()
        c_wma[bi] = (nc * (ac - yc)**2).sum(); c_wmb[bi] = (nc * (pc - yc)**2).sum()

    # Vectorized exact 2,500x bootstrap draws of block counts (each drawn block copy keeps its own unique cells!)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, B_num, size=(n_boot, B_num))
    # Frequency matrix M: (n_boot, B_num)
    M = np.zeros((n_boot, B_num), dtype=np.float64)
    for r in range(n_boot):
        M[r] = np.bincount(draws[r], minlength=B_num)

    # Point R2 for A and B
    N_tot = M @ pt_n
    Y_mean = (M @ pt_sy) / N_tot
    SST = (M @ pt_sy2) - N_tot * (Y_mean ** 2)
    ptA = 1.0 - (M @ pt_ea) / np.maximum(SST, 1e-6)
    ptB = 1.0 - (M @ pt_eb) / np.maximum(SST, 1e-6)

    # 0.1-deg raw & TRUE wR2 (EXACT algebraic identity when every draw copy keeps unique (draw_id, cell01)!)
    # Notice: sum_c n_c * (sw2 / n_c) / sum_c n_c == sw2 * n_cells / N_tot!! Exact identity!
    C_N = M @ c_nc
    C_K = M @ c_ncells
    SW2 = (M @ c_ssw) / np.maximum(1.0, C_N - C_K)
    WN  = SW2 * C_K / C_N
    YB  = (M @ c_wy) / C_N
    WV  = (M @ c_wy2) / C_N - YB ** 2
    WMA = (M @ c_wma) / C_N
    WMB = (M @ c_wmb) / C_N
    rawA = 1.0 - WMA / np.maximum(WV, 1e-6)
    rawB = 1.0 - WMB / np.maximum(WV, 1e-6)
    ok_t = (WV - WN) > 0.05 * WV
    trA = np.where(ok_t, 1.0 - np.maximum(0.0, WMA - WN) / np.maximum(WV - WN, 1e-6), np.nan)
    trB = np.where(ok_t, 1.0 - np.maximum(0.0, WMB - WN) / np.maximum(WV - WN, 1e-6), np.nan)

    def summ(diff_arr, abs_arr):
        f = np.isfinite(diff_arr) & np.isfinite(abs_arr)
        d, a = diff_arr[f], abs_arr[f]
        return {
            "n_valid": int(f.sum()),
            "delta_mean": round(float(np.mean(d)), 4),
            "delta_ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
            "P_gt_0": round(float(np.mean(d > 0.0)), 4),
            "abs_ci95": [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)],
        }

    return {"pt": summ(ptA - ptB, ptA), "raw01": summ(rawA - rawB, rawA), "true01": summ(trA - trB, trA)}

def eval_model_all(name, pA_oof_or_tr, pS_oof_or_tr, pA_va, pS_va, pA_te, pS_te, is_oof=False, note=""):
    res = {}
    te_100m = df.loc[te_m, "positional_uncertainty"].eq("Circa 100 m").to_numpy()
    te_conf_ex = sc.loc[te_m, "S_is_confirmed_exact"].to_numpy() == 1
    te_rc      = sc.loc[te_m, "S_is_right_censored"].to_numpy() == 1
    for tgt, y_all, p_tr, p_va, p_te in [
        ("A", yA_raw, pA_oof_or_tr, pA_va, pA_te),
        ("S", yS_raw, pS_oof_or_tr, pS_va, pS_te),
    ]:
        yt_tr, yt_va, yt_te = y_all[tr_b], y_all[va_m], y_all[te_m]
        m_tr, m_va, m_te = np.isfinite(yt_tr), np.isfinite(yt_va), np.isfinite(yt_te)
        r_tr = float(r2_score(yt_tr[m_tr], p_tr[m_tr]))
        r_va = float(r2_score(yt_va[m_va], p_va[m_va]))
        r_te = float(r2_score(yt_te[m_te], p_te[m_te]))
        tr_rw, tr_tw, _, _, tr_wm = eval_01_metrics(yt_tr[m_tr], p_tr[m_tr], cell_str[tr_b][m_tr])
        va_rw, va_tw, _, _, va_wm = eval_01_metrics(yt_va[m_va], p_va[m_va], cell_str[va_m][m_va])
        te_rw, te_tw, te_eq, te_n2, te_wm = eval_01_metrics(yt_te[m_te], p_te[m_te], cell_str[te_m][m_te])
        rm = float(np.sqrt(np.mean((yt_te[m_te] - p_te[m_te]) ** 2)))
        r100 = float(r2_score(yt_te[te_100m & m_te], p_te[te_100m & m_te]))
        r_cex = float(r2_score(yt_te[te_conf_ex & m_te], p_te[te_conf_ex & m_te])) if tgt == "S" else np.nan
        r_rc  = float(r2_score(yt_te[te_rc & m_te], p_te[te_rc & m_te])) if tgt == "S" else np.nan
        # Per-fold OOF raw wR2 when is_oof=True!
        fold_raws = []
        if is_oof:
            cv_tr = cv5[tr_b]
            for f in range(5):
                mf = (cv_tr == f) & m_tr
                frw, _, _, _, _ = eval_01_metrics(yt_tr[mf], p_tr[mf], cell_str[tr_b][mf])
                fold_raws.append(round(frw, 4))
        res[tgt] = {
            "target": tgt, "model": name, "eval_mode": "OOF5_25km" if is_oof else "Full100_InSampleTr",
            "note": note,
            "Tr_or_OOF_ptR2": round(r_tr, 4), "Tr_or_OOF_01raw": round(tr_rw, 4), "Tr_or_OOF_01TRUE": round(tr_tw, 4),
            "Val_ptR2": round(r_va, 4), "Val_01raw": round(va_rw, 4), "Val_01TRUE": round(va_tw, 4),
            "Test_ptR2": round(r_te, 4), "Gap": round(r_tr - r_te, 4), "Test_RMSE": round(rm, 2),
            "Test_01raw": round(te_rw, 4), "Test_01TRUE": round(te_tw, 4), "Test_01eq": round(te_eq, 4),
            "Test_01n2": round(te_n2, 4), "Test_01_wMSE": round(te_wm, 2),
            "Test_100m_ptR2": round(r100, 4),
            "Test_S_confCont_ptR2": round(r_cex, 4) if np.isfinite(r_cex) else np.nan,
            "Test_S_rightCens_ptR2": round(r_rc, 4) if np.isfinite(r_rc) else np.nan,
            "OOF_fold_01raws": fold_raws,
        }
    viol = float((pS_te < pA_te).mean() * 100.0)
    res["A"]["phys_viol_S_lt_A_pct"] = round(viol, 3)
    res["S"]["phys_viol_S_lt_A_pct"] = round(viol, 3)
    lbl = "OOF" if is_oof else "Tr "
    print(f"  [{name:28s}] A: {lbl}={res['A']['Tr_or_OOF_ptR2']:.4f}/{res['A']['Tr_or_OOF_01raw']:.4f} Va={res['A']['Val_ptR2']:.4f} Te={res['A']['Test_ptR2']:.4f} 0.1R={res['A']['Test_01raw']:.4f} 0.1T={res['A']['Test_01TRUE']:.4f} | "
          f"S: {lbl}={res['S']['Tr_or_OOF_ptR2']:.4f}/{res['S']['Tr_or_OOF_01raw']:.4f} Va={res['S']['Val_ptR2']:.4f} Te={res['S']['Test_ptR2']:.4f} 0.1R={res['S']['Test_01raw']:.4f} 0.1T={res['S']['Test_01TRUE']:.4f}", flush=True)
    return res

# ==============================================================================
# PHASE 1: STRICTLY NESTED outer->inner CLEAN EXTRA-31K TEACHER (C(5,2)=10 PAIRS!)
# ==============================================================================
print("\n=== [PHASE 1] Building Strictly Nested outer->inner Clean Extra-31k Teacher (>=25.00km from BOTH F & g!) ===", flush=True)
t_cols_nc = [c for c in tracks["S11R2_GlobalUniform"] if c not in COORD_COLS and df.loc[tr_ex, c].notna().mean() >= 0.75]
print(f"  Clean Teacher features (non-coord GlobalUniform >=75% extra cov): {len(t_cols_nc)}", flush=True)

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
ex_min_d = np.zeros((len(ex_idx), 5), dtype=np.float64)
for f in range(5):
    d_f, _ = cKDTree(xyz[tr_b & (cv5 == f)]).query(xyz[ex_idx], k=1)
    ex_min_d[:, f] = 2.0 * EARTH_R * np.arcsin(np.clip(d_f / 2.0, 0.0, 1.0))

# Strictly separate confirmed_A (WoSIS confirmed ONLY — never mixing KSSL unknown!)
ok_A_conf = sc["A_status_r2"].eq("confirmed_A").to_numpy() & np.isfinite(yA_raw)
ok_S_all  = np.isfinite(yS_raw)
ok_S_conf = (sc["S_is_confirmed_any"].to_numpy() == 1) & np.isfinite(yS_raw)

teach_diag = {
    "n_extra_wosis_A_confirmed": int((df["split"].eq("train_extra_wosis").to_numpy() & ok_A_conf).sum()),
    "n_extra_wosis_A_right_censored": int((df["split"].eq("train_extra_wosis").to_numpy() & sc["A_status_r2"].eq("right_censored_A").to_numpy()).sum()),
    "n_extra_kssl_A_unknown": int((df["split"].eq("train_extra_kssl").to_numpy() & np.isfinite(yA_raw)).sum()),
    "n_extra_S_all": int((tr_ex & ok_S_all).sum()),
    "n_extra_S_conf": int((tr_ex & ok_S_conf).sum()),
}
print(f"  Extra Teacher source counts: {teach_diag}", flush=True)

teach_cache_pq = OUT / "s11_r2_nested_teacher.npz"
if teach_cache_pq.exists():
    tz = np.load(teach_cache_pq)
    T_OUTER = {k: tz[k] for k in tz.files}
    print(f"  Loaded cached nested Extra-31k teacher ({len(T_OUTER)} arrays)!", flush=True)
else:
    # For each target:
    #   outer_pred[F]: shape (N, 3) -> predictions on ALL N rows when outer fold F is held out!
    #     - On inner fold g != F: uses model trained on Extra with min_dist(F)>=25 & min_dist(g)>=25!
    #     - On outer fold F, val, test: uses model trained on Extra with min_dist(F)>=25 (and >=25 from val/test)!
    #   full_pred: shape (N, 3) -> for Full100: train fold f gets excl({f}), val/test get excl({}) (all >=25.05km from val/test)!
    teach_specs = [("A_conf", yA_raw, ok_A_conf), ("S_all", yS_raw, ok_S_all), ("S_conf", yS_raw, ok_S_conf)]
    tr_idx_by_f = [np.flatnonzero(tr_b & (cv5 == f)) for f in range(5)]
    vt_idx = np.flatnonzero(va_m | te_m)

    def fit_ex_cb(far_ex_mask, y_tgt, valid_m, seed):
        m_fit = far_ex_mask & valid_m
        es_m = (np.floor(df["longitude"].to_numpy(float) * 2).astype(int) % 7 == (seed % 7))
        m_t, m_e = m_fit & (~es_m), m_fit & es_m
        cb = CatBoostRegressor(iterations=650, learning_rate=0.05, depth=5, l2_leaf_reg=25.0, rsm=0.5,
                               min_data_in_leaf=35, random_seed=seed, thread_count=20, early_stopping_rounds=80, verbose=False)
        cb.fit(Pool(X_t_nc.loc[m_t], y_tgt[m_t], cat_features=cidx_t_nc),
               eval_set=Pool(X_t_nc.loc[m_e], y_tgt[m_e], cat_features=cidx_t_nc), use_best_model=True)
        return cb

    T_OUTER = {}
    for F_out in range(5):
        T_OUTER[f"outer_{F_out}"] = np.zeros((N, 3), dtype=np.float32)
    T_OUTER["full100"] = np.zeros((N, 3), dtype=np.float32)

    for ti, (tname, ytgt, valm) in enumerate(teach_specs):
        # 1) 10 symmetric unordered pairs {f1, f2} for strict inner-fold isolation!
        for f1 in range(5):
            for f2 in range(f1 + 1, 5):
                far = np.zeros(N, dtype=bool)
                far[ex_idx[(ex_min_d[:, f1] >= 25.00) & (ex_min_d[:, f2] >= 25.00)]] = True
                cb = fit_ex_cb(far, ytgt, valm, seed=200 + ti * 20 + f1 * 5 + f2)
                # Predict f2 inside outer f1, AND predict f1 inside outer f2!
                p_f2 = cb.predict(Pool(X_t_nc.iloc[tr_idx_by_f[f2]], cat_features=cidx_t_nc)).astype(np.float32)
                p_f1 = cb.predict(Pool(X_t_nc.iloc[tr_idx_by_f[f1]], cat_features=cidx_t_nc)).astype(np.float32)
                T_OUTER[f"outer_{f1}"][tr_idx_by_f[f2], ti] = p_f2
                T_OUTER[f"outer_{f2}"][tr_idx_by_f[f1], ti] = p_f1
        # 2) 5 single-fold exclusions {F} -> predicts F, val, test for outer_F AND fold F for full100!
        for F_out in range(5):
            far = np.zeros(N, dtype=bool)
            far[ex_idx[ex_min_d[:, F_out] >= 25.00]] = True
            cb = fit_ex_cb(far, ytgt, valm, seed=400 + ti * 10 + F_out)
            recv = np.concatenate([tr_idx_by_f[F_out], vt_idx])
            p_r = cb.predict(Pool(X_t_nc.iloc[recv], cat_features=cidx_t_nc)).astype(np.float32)
            T_OUTER[f"outer_{F_out}"][recv, ti] = p_r
            T_OUTER["full100"][tr_idx_by_f[F_out], ti] = p_r[:len(tr_idx_by_f[F_out])]
        # 3) Full Extra (already >=25.05km from val/test) -> predicts val/test for full100!
        far_all = np.zeros(N, dtype=bool); far_all[ex_idx] = True
        cb_all = fit_ex_cb(far_all, ytgt, valm, seed=600 + ti)
        T_OUTER["full100"][vt_idx, ti] = cb_all.predict(Pool(X_t_nc.iloc[vt_idx], cat_features=cidx_t_nc)).astype(np.float32)
        yt_ref = yA_raw if ti == 0 else yS_raw
        p_te_t = T_OUTER["full100"][te_m, ti]
        p_tr_t = T_OUTER["full100"][tr_b, ti]
        bias_te = float(np.mean(p_te_t - yt_ref[te_m]))
        slope_tr = float(np.polyfit(p_tr_t[np.isfinite(yt_ref[tr_b])], yt_ref[tr_b][np.isfinite(yt_ref[tr_b])], 1)[0])
        sp_te = float(spearmanr(p_te_t, yt_ref[te_m])[0])
        r2_te = float(r2_score(yt_ref[te_m], p_te_t))
        teach_diag[tname] = {"test_R2": round(r2_te, 4), "test_bias_cm": round(bias_te, 2), "train_slope": round(slope_tr, 4), "test_spearman": round(sp_te, 4)}
        print(f"  [Nested Teacher {tname:6s}] Test R2={r2_te:.4f}, bias={bias_te:+.2f}cm, slope={slope_tr:.3f}, Spearman={sp_te:.4f} ({time.time()-t0:.1f}s)", flush=True)
    np.savez_compressed(teach_cache_pq, **T_OUTER)

# ==============================================================================
# PHASE 2: STRICTLY NESTED outer->inner CLEAN 2D 0.1° PATCH CNN (NO geo3, NO emb!)
# ==============================================================================
print("\n=== [PHASE 2] Building Strictly Nested outer->inner Clean 2D 0.1° Patch CNN (NO geo3, Fixed 18ep!) ===", flush=True)
npz = np.load(S10 / "stage10_all_01deg_patches_10x30x30.npz", allow_pickle=True)
PATCH_TENSOR = np.nan_to_num(npz["patches"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
c_keys = npz["cell_keys"]
has_dem_arr = npz["has_dem"].astype(bool)
has_wc_arr  = npz["has_wc"].astype(bool)
ck_to_i = {str(k): i for i, k in enumerate(c_keys)}

lat10 = np.floor(df["latitude"].to_numpy(np.float64) * 10.0).astype(int)
lon10 = np.floor(df["longitude"].to_numpy(np.float64) * 10.0).astype(int)
pt_cid = np.full(N, -1, dtype=np.int32)
has_patch = np.zeros(N, dtype=np.float32)
has_dem_pt = np.zeros(N, dtype=np.float32)
has_wc_pt  = np.zeros(N, dtype=np.float32)
for i, (a, b) in enumerate(zip(lat10, lon10)):
    idx_c = ck_to_i.get(f"{a}_{b}", -1)
    if idx_c >= 0:
        pt_cid[i] = idx_c
        has_patch[i] = 1.0
        has_dem_pt[i] = float(has_dem_arr[idx_c])
        has_wc_pt[i]  = float(has_wc_arr[idx_c])
# Append one explicit zero-patch slot at end for any missing keys (NEVER borrow index 0!)
ZERO_SLOT = len(PATCH_TENSOR)
PATCH_T_PAD = np.concatenate([PATCH_TENSOR, np.zeros((1, 10, 30, 30), dtype=np.float32)], axis=0)
pt_cid_safe = np.where(pt_cid >= 0, pt_cid, ZERO_SLOT).astype(np.int32)
print(f"  2D Patch coverage on benchmark (41,630): has_patch={has_patch[bench_m].mean()*100:.3f}%, has_dem={has_dem_pt[bench_m].mean()*100:.3f}%, has_wc={has_wc_pt[bench_m].mean()*100:.3f}%", flush=True)

rx_all = np.clip(df["pt01_rx"].fillna(0.5).to_numpy(np.float32), 0.01, 0.99)
ry_all = np.clip(df["pt01_ry"].fillna(0.5).to_numpy(np.float32), 0.01, 0.99)
PATCH_CPU = torch.from_numpy(PATCH_T_PAD)
RX_CPU    = torch.from_numpy(rx_all)
RY_CPU    = torch.from_numpy(ry_all)
MASK_CPU  = torch.from_numpy(np.column_stack([has_dem_pt, has_wc_pt, has_patch]).astype(np.float32))

def apply_d4(x_img, rx, ry, k_rot, do_flip):
    if do_flip:
        x_img = torch.flip(x_img, dims=[3]); rx = 1.0 - rx
    if k_rot == 1:
        x_img = torch.rot90(x_img, 1, dims=[2, 3]); rx, ry = ry, 1.0 - rx
    elif k_rot == 2:
        x_img = torch.rot90(x_img, 2, dims=[2, 3]); rx, ry = 1.0 - rx, 1.0 - ry
    elif k_rot == 3:
        x_img = torch.rot90(x_img, 3, dims=[2, 3]); rx, ry = 1.0 - ry, rx
    return x_img, rx, ry

def grid_sample_point(fmap, rx, ry):
    grid = torch.cat([(rx * 2.0 - 1.0).view(-1, 1, 1, 1), (ry * 2.0 - 1.0).view(-1, 1, 1, 1)], dim=-1)
    return F.grid_sample(fmap, grid, mode="bilinear", align_corners=False).squeeze(-1).squeeze(-1)

class ConvResBlock2D(nn.Module):
    def __init__(self, c_in, c_out, stride=1, drop=0.18):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.gn1   = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2   = nn.GroupNorm(min(8, c_out), c_out)
        self.drop  = nn.Dropout2d(drop)
        self.skip  = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(min(8, c_out), c_out)) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x):
        h = self.gn2(self.conv2(self.drop(F.silu(self.gn1(self.conv1(x))))))
        return F.silu(h + self.skip(x))

class CleanPatchCNN2D(nn.Module):
    """ZERO geo3 lat/lon, ZERO unaligned embeddings -> ONLY [A_std, S_std] + explicit mask gating!"""
    def __init__(self, c_in=10, drop=0.22):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c_in, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.SiLU())
        self.b1 = ConvResBlock2D(24, 32, stride=1, drop=drop)
        self.b2 = ConvResBlock2D(32, 48, stride=2, drop=drop)
        self.b3 = ConvResBlock2D(48, 64, stride=2, drop=drop)
        self.head = nn.Sequential(
            nn.Linear(208 + 3, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(96, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(32, 2),
        )

    def forward(self, img, rx, ry, m3):
        f1 = self.b1(self.stem(img))
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        pt1 = grid_sample_point(f1, rx, ry)
        pt2 = grid_sample_point(f2, rx, ry)
        g_avg = f3.mean(dim=(2, 3))
        g_max = f3.amax(dim=(2, 3))
        return self.head(torch.cat([pt1, pt2, g_avg, g_max, m3], dim=1))

def fit_and_predict_clean_cnn(fit_idx, pred_idx_list, seed=101, n_ep=18):
    """Fits strictly on fit_idx (fixed 18 epochs Cosine, ZERO val/receiving early stopping!), predicts each idx array with 4x D4 TTA!"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    muA, sdA = float(np.nanmean(yA_raw[fit_idx])), max(float(np.nanstd(yA_raw[fit_idx])), 1e-4)
    muS, sdS = float(np.nanmean(yS_raw[fit_idx])), max(float(np.nanstd(yS_raw[fit_idx])), 1e-4)
    yAz = np.where(np.isfinite(yA_raw[fit_idx]), (yA_raw[fit_idx] - muA) / sdA, 0.0).astype(np.float32)
    mA  = np.isfinite(yA_raw[fit_idx]).astype(np.float32)
    ySz = np.where(np.isfinite(yS_raw[fit_idx]), (yS_raw[fit_idx] - muS) / sdS, 0.0).astype(np.float32)
    mS  = np.isfinite(yS_raw[fit_idx]).astype(np.float32)

    mod = CleanPatchCNN2D().to(DEV)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    bs = 512
    for ep in range(n_ep):
        mod.train()
        perm = np.random.permutation(len(fit_idx))
        for i0 in range(0, len(fit_idx), bs):
            bi = perm[i0:i0+bs]
            sl = fit_idx[bi]
            img = PATCH_CPU[pt_cid_safe[sl]].to(DEV, non_blocking=True)
            rx  = RX_CPU[sl].to(DEV, non_blocking=True)
            ry  = RY_CPU[sl].to(DEV, non_blocking=True)
            m3  = MASK_CPU[sl].to(DEV, non_blocking=True)
            kr  = random.randint(0, 3); fl = random.random() < 0.5
            img, rx, ry = apply_d4(img, rx, ry, kr, fl)
            yAb = torch.from_numpy(yAz[bi]).to(DEV); mAb = torch.from_numpy(mA[bi]).to(DEV)
            ySb = torch.from_numpy(ySz[bi]).to(DEV); mSb = torch.from_numpy(mS[bi]).to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = mod(img, rx, ry, m3)
                lA = (F.huber_loss(pr[:, 0].float(), yAb, delta=1.5, reduction="none") * mAb).sum() / mAb.sum().clamp(min=1.0)
                lS = (F.huber_loss(pr[:, 1].float(), ySb, delta=1.5, reduction="none") * mSb).sum() / mSb.sum().clamp(min=1.0)
                loss = lA + lS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step()
        sch.step()

    mod.eval()
    tta_cfgs = [(0, False), (1, False), (2, False), (0, True)]
    outs = []
    with torch.no_grad():
        for pidx in pred_idx_list:
            out_p = np.zeros((len(pidx), 2), dtype=np.float32)
            for i0 in range(0, len(pidx), 1024):
                sl = pidx[i0:i0+1024]
                img = PATCH_CPU[pt_cid_safe[sl]].to(DEV, non_blocking=True)
                rx  = RX_CPU[sl].to(DEV, non_blocking=True)
                ry  = RY_CPU[sl].to(DEV, non_blocking=True)
                m3  = MASK_CPU[sl].to(DEV, non_blocking=True)
                acc = 0.0
                for kr, fl in tta_cfgs:
                    im_a, rx_a, ry_a = apply_d4(img, rx, ry, kr, fl)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        acc = acc + mod(im_a, rx_a, ry_a, m3).float()
                out_p[i0:i0+1024] = (acc / len(tta_cfgs)).cpu().numpy()
            out_p[:, 0] = out_p[:, 0] * sdA + muA
            out_p[:, 1] = out_p[:, 1] * sdS + muS
            outs.append(out_p)
    return outs

# Unit Test 2: Outer-fold label-shuffle bit-for-bit invariance on CleanPatchCNN2D!
f0_idx = np.flatnonzero(tr_b & (cv5 == 0))
d0_idx = np.flatnonzero(tr_b & (cv5 != 0))
chk_a = fit_and_predict_clean_cnn(d0_idx, [f0_idx[:64]], seed=777, n_ep=2)[0]
yA_save, yS_save = yA_raw[f0_idx].copy(), yS_raw[f0_idx].copy()
yA_raw[f0_idx] = -9999.0; yS_raw[f0_idx] = 9999.0
chk_b = fit_and_predict_clean_cnn(d0_idx, [f0_idx[:64]], seed=777, n_ep=2)[0]
yA_raw[f0_idx] = yA_save; yS_raw[f0_idx] = yS_save
assert np.max(np.abs(chk_a - chk_b)) < 1e-6, f"Outer-fold invariance FAILED: max diff={np.max(np.abs(chk_a - chk_b))}"
print(f"  [UNIT TEST 2 PASS] Outer-fold label-perturbation invariance PASSED (max_diff={np.max(np.abs(chk_a - chk_b)):.2e})!", flush=True)

cnn_cache = OUT / "s11_r2_nested_cnn2d.npz"
if cnn_cache.exists():
    cz = np.load(cnn_cache)
    CNN_OUTER = {k: cz[k] for k in cz.files}
    print(f"  Loaded cached nested Clean 2D CNN ({len(CNN_OUTER)} arrays)!", flush=True)
else:
    CNN_OUTER = {f"outer_{F_out}": np.zeros((N, 2), dtype=np.float32) for F_out in range(5)}
    CNN_OUTER["full100"] = np.zeros((N, 2), dtype=np.float32)
    tr_idx_by_f = [np.flatnonzero(tr_b & (cv5 == f)) for f in range(5)]
    vt_idx = np.flatnonzero(va_m | te_m)
    # 10 symmetric inner pairs {f1, f2}
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            fit_i = np.flatnonzero(tr_b & (cv5 != f1) & (cv5 != f2))
            p_f1, p_f2 = fit_and_predict_clean_cnn(fit_i, [tr_idx_by_f[f1], tr_idx_by_f[f2]], seed=300 + f1 * 5 + f2, n_ep=18)
            CNN_OUTER[f"outer_{f1}"][tr_idx_by_f[f2]] = p_f2
            CNN_OUTER[f"outer_{f2}"][tr_idx_by_f[f1]] = p_f1
    # 5 outer single-fold exclusions {F}
    for F_out in range(5):
        fit_i = np.flatnonzero(tr_b & (cv5 != F_out))
        p_F, p_vt = fit_and_predict_clean_cnn(fit_i, [tr_idx_by_f[F_out], vt_idx], seed=500 + F_out, n_ep=18)
        CNN_OUTER[f"outer_{F_out}"][tr_idx_by_f[F_out]] = p_F
        CNN_OUTER[f"outer_{F_out}"][vt_idx] = p_vt
        CNN_OUTER["full100"][tr_idx_by_f[F_out]] = p_F
    # 1 Full100 fit on all 26,675 train -> val/test
    p_vt_full = fit_and_predict_clean_cnn(np.flatnonzero(tr_b), [vt_idx], seed=600, n_ep=18)[0]
    CNN_OUTER["full100"][vt_idx] = p_vt_full
    np.savez_compressed(cnn_cache, **CNN_OUTER)
    rA_oof = r2_score(yA_raw[tr_b], CNN_OUTER["full100"][tr_b, 0])
    rS_oof = r2_score(yS_raw[tr_b], CNN_OUTER["full100"][tr_b, 1])
    rA_te  = r2_score(yA_raw[te_m], CNN_OUTER["full100"][te_m, 0])
    rS_te  = r2_score(yS_raw[te_m], CNN_OUTER["full100"][te_m, 1])
    print(f"  [Clean 2D CNN Standalone (NO geo3, 18ep)] OOF25km: A={rA_oof:.4f}, S={rS_oof:.4f} | Test: A={rA_te:.4f}, S={rS_te:.4f} ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# CLEAN PREPROCESSOR + COMPLETE-CELL BATCHER + TABM ARCHITECTURES
# ==============================================================================
def build_dl_matrix_with_extras(base_cols, extra_mat_N, fit_mask):
    """Fits RobustScaler, quantiles & top-24 MISSING/OTHER cats STRICTLY on fit_mask!"""
    num_c = [c for c in base_cols if c not in EXPLICIT_CATS and pd.api.types.is_numeric_dtype(df[c])]
    cat_c = [c for c in base_cols if c not in num_c]

    cont_list, flag_list = [], []
    for c in num_c:
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)
        if not np.isfinite(v[fit_mask]).any():
            continue
        miss = (~np.isfinite(v)).astype(np.float32)
        med = float(np.nanmedian(v[fit_mask]))
        vf = np.where(np.isfinite(v), v, med)
        lo, hi = np.quantile(vf[fit_mask], [0.001, 0.999])
        cont_list.append(np.clip(vf, lo, hi).astype(np.float32))
        mr = float(miss[fit_mask].mean())
        if 0.005 < mr < 0.98:
            flag_list.append(miss)

    # Append fold-specific nested extra continuous features (e.g. teacher, CNN, calibrated teacher!)
    if extra_mat_N is not None and extra_mat_N.shape[1] > 0:
        for j in range(extra_mat_N.shape[1]):
            v = extra_mat_N[:, j].astype(np.float64)
            med = float(np.nanmedian(v[fit_mask])) if np.isfinite(v[fit_mask]).any() else 0.0
            vf = np.where(np.isfinite(v), v, med)
            lo, hi = np.quantile(vf[fit_mask], [0.001, 0.999])
            cont_list.append(np.clip(vf, lo, hi).astype(np.float32))

    X_cont = np.column_stack(cont_list)
    scaler = RobustScaler().fit(X_cont[fit_mask])
    X_cont_s = np.clip(scaler.transform(X_cont), -8.0, 8.0).astype(np.float32)
    n_cont = X_cont_s.shape[1]

    ohe_list = []
    for c in cat_c:
        s = df[c].astype("string").fillna("__MISSING__").astype(str)
        vc = s.iloc[fit_mask].value_counts()
        top_cats = [k for k in vc[vc >= 25].index[:24].tolist() if k != "__MISSING__"]
        top_set = set(top_cats)
        if (s.iloc[fit_mask] == "__MISSING__").mean() > 0.005:
            ohe_list.append((s == "__MISSING__").to_numpy(np.float32)[:, None])
        for cv_v in top_cats:
            ohe_list.append((s == cv_v).to_numpy(np.float32)[:, None])
        is_oth = (~s.isin(top_set) & (s != "__MISSING__")).to_numpy(np.float32)[:, None]
        if is_oth[fit_mask].mean() > 0.005:
            ohe_list.append(is_oth)

    parts = [X_cont_s]
    if flag_list:
        parts.append(np.column_stack(flag_list).astype(np.float32))
    if ohe_list:
        parts.extend(ohe_list)
    return np.hstack(parts).astype(np.float32), n_cont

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

def make_complete_cell_batches(idx_arr, batch_target=512, rng=None):
    c_sub = cell_int[idx_arr]
    order = np.argsort(c_sub, kind="mergesort")
    idx_s, c_s = idx_arr[order], c_sub[order]
    splits = np.flatnonzero(np.diff(c_s)) + 1
    groups = np.split(idx_s, splits)
    if rng is not None:
        perm = rng.permutation(len(groups))
        groups = [groups[i] for i in perm]
    batches, cur, cur_n = [], [], 0
    for g in groups:
        if cur_n > 0 and cur_n + len(g) > batch_target:
            batches.append(np.concatenate(cur)); cur, cur_n = [], 0
        cur.append(g); cur_n += len(g)
    if cur:
        batches.append(np.concatenate(cur))
    return batches

class TabMR2(nn.Module):
    def __init__(self, d_in, k=32, d_block=448, n_blocks=3, dropout=0.38,
                 use_apmoe=False, mode="base"):
        super().__init__()
        self.use_apmoe = use_apmoe
        self.mode = mode  # base | regime_moe | regime_param_match | bounded_hazard_detach | bounded_hazard_joint | aft_fixed
        self.backbone = TabM.make(n_num_features=d_in, d_out=d_block, k=k, n_blocks=n_blocks, d_block=d_block, dropout=dropout)
        if use_apmoe:
            self.hA_nat = nn.Linear(d_block, 1)
            self.hA_ap  = nn.Linear(d_block, 1)
            self.hA_glb = nn.Linear(d_block, 1)
        else:
            self.hA_glb = nn.Linear(d_block, 1)
        self.hS_base = nn.Linear(d_block, 1)
        self.hAux_cnt = nn.Linear(d_block, 3)
        self.hAux_bin = nn.Linear(d_block, 1)

        if mode in ("regime_moe", "regime_param_match"):
            self.hS_d0 = nn.Linear(d_block, 1)
            self.hS_d1 = nn.Linear(d_block, 1)
            self.hS_gate = nn.Linear(d_block, 1)
            # Zero-init residual offsets per Codex spec!
            nn.init.zeros_(self.hS_d0.weight); nn.init.zeros_(self.hS_d0.bias)
            nn.init.zeros_(self.hS_d1.weight); nn.init.zeros_(self.hS_d1.bias)
        elif mode in ("bounded_hazard_detach", "bounded_hazard_joint"):
            self.hS_haz = nn.Linear(d_block, 25)
            # Initialize logits softly toward ~100cm mean depth (hazard ~0.08 per 10cm bin)
            nn.init.constant_(self.hS_haz.bias, -2.5)
        elif mode == "aft_fixed":
            self.hS_aft_mu  = nn.Linear(d_block, 1)
            self.hS_aft_lsg = nn.Linear(d_block, 1)
            nn.init.constant_(self.hS_aft_mu.bias, 4.5)
            nn.init.constant_(self.hS_aft_lsg.bias, -0.5)

    def forward(self, x, p_ap):
        h = F.silu(self.backbone(x))  # (B, K, d)
        if self.use_apmoe:
            pa = p_ap[:, None]
            oA = 0.5 * ((1.0 - pa) * self.hA_nat(h).squeeze(-1) + pa * self.hA_ap(h).squeeze(-1)) + 0.5 * self.hA_glb(h).squeeze(-1)
        else:
            oA = self.hA_glb(h).squeeze(-1)
        mS = self.hS_base(h).squeeze(-1)
        oAuxC = self.hAux_cnt(h)
        oAuxB = self.hAux_bin(h).squeeze(-1)
        extra = {}

        if self.mode == "regime_moe":
            g_logit = self.hS_gate(h).squeeze(-1)
            g = torch.sigmoid(g_logit)
            d0 = self.hS_d0(h).squeeze(-1)
            d1 = self.hS_d1(h).squeeze(-1)
            oS = mS + (1.0 - g) * d0 + g * d1
            extra = {"g_logit": g_logit, "d0": d0, "d1": d1}
        elif self.mode == "regime_param_match":
            # Exact same parameter count, ungated additive residual head!
            _ = self.hS_gate(h) * 0.0
            d0 = self.hS_d0(h).squeeze(-1)
            d1 = self.hS_d1(h).squeeze(-1)
            oS = mS + 0.5 * d0 + 0.5 * d1
            extra = {"d0": d0, "d1": d1}
        elif self.mode == "bounded_hazard_detach":
            oS = mS
            extra = {"haz_logits": self.hS_haz(h.detach())}
        elif self.mode == "bounded_hazard_joint":
            oS = mS
            extra = {"haz_logits": self.hS_haz(h)}
        elif self.mode == "aft_fixed":
            oS = mS
            extra = {"aft_mu": self.hS_aft_mu(h).squeeze(-1), "aft_lsig": self.hS_aft_lsg(h).squeeze(-1)}
        else:
            oS = mS
        return oA, oS, oAuxC, oAuxB, extra

def build_fold_extras(key, use_teacher="raw", use_cnn=False, fit_mask=None):
    """Builds strictly fold-isolated extra continuous columns for key in {'outer_0'..'outer_4', 'full100'}!"""
    mats = []
    if use_teacher == "raw":
        mats.append(T_OUTER[key])
    elif use_teacher == "cal":
        raw_t = T_OUTER[key]
        cal_cols = []
        # Fit low-DOF linear calibration y = a + b * teacher + ECDF rank strictly on fit_mask!
        for j, yt_ref in [(0, yA_raw), (1, yS_raw), (2, yS_raw)]:
            tv = raw_t[:, j].astype(np.float64)
            ok = fit_mask & np.isfinite(tv) & np.isfinite(yt_ref)
            b_slp, a_int = np.polyfit(tv[ok], yt_ref[ok], 1)
            cal_cols.append((a_int + b_slp * tv).astype(np.float32)[:, None])
            # Fixed training ECDF rank!
            sorted_ref = np.sort(tv[ok])
            ecdf_r = np.searchsorted(sorted_ref, tv, side="right") / float(len(sorted_ref))
            cal_cols.append(ecdf_r.astype(np.float32)[:, None])
        mats.append(np.hstack(cal_cols))
    if use_cnn:
        mats.append(CNN_OUTER[key])
        mats.append(has_patch[:, None])
    return np.hstack(mats).astype(np.float32) if mats else None

def fit_tabm_single_split(base_cols, extra_mat_N, fit_mask, eval_masks, lamA=0.0, lamS=0.0,
                          use_apmoe=False, mode="base", seeds=(42, 137, 2026), n_ep=32):
    """
    Trains 3-seed TabM with unified 32-epoch Cosine schedule & SINGLE final checkpoint (Codex Section 4!).
    Returns dict of predictions on each mask in eval_masks + optional survival/gate diagnostics!
    """
    X_all, n_cont = build_dl_matrix_with_extras(base_cols, extra_mat_N, fit_mask)
    Z_aux, M_aux, Y_bin, M_bin = prep_aux_targets(fit_mask)
    X_gpu = torch.from_numpy(X_all).to(DEV)
    Z_gpu = torch.from_numpy(Z_aux).to(DEV); M_gpu = torch.from_numpy(M_aux).to(DEV)
    Yb_gpu = torch.from_numpy(Y_bin).to(DEV); Mb_gpu = torch.from_numpy(M_bin).to(DEV)

    fit_idx = np.flatnonzero(fit_mask)
    mA_fit = fit_mask & np.isfinite(yA_raw)
    mS_fit = fit_mask & np.isfinite(yS_raw)
    muA, sdA = float(yA_raw[mA_fit].mean()), max(float(yA_raw[mA_fit].std()), 1e-4)
    muS, sdS = float(yS_raw[mS_fit].mean()), max(float(yS_raw[mS_fit].std()), 1e-4)

    yAz_gpu = torch.from_numpy(np.where(np.isfinite(yA_raw), (yA_raw - muA) / sdA, 0.0).astype(np.float32)).to(DEV)
    mA_gpu  = torch.from_numpy(np.isfinite(yA_raw).astype(np.float32)).to(DEV)
    ySz_gpu = torch.from_numpy(np.where(np.isfinite(yS_raw), (yS_raw - muS) / sdS, 0.0).astype(np.float32)).to(DEV)
    mS_gpu  = torch.from_numpy(np.isfinite(yS_raw).astype(np.float32)).to(DEV)

    eval_idx_map = {k: np.flatnonzero(m) for k, m in eval_masks.items()}
    out_A = {k: np.zeros(len(ix), dtype=np.float64) for k, ix in eval_idx_map.items()}
    out_S = {k: np.zeros(len(ix), dtype=np.float64) for k, ix in eval_idx_map.items()}
    out_extra = {k: np.zeros(len(ix), dtype=np.float64) for k, ix in eval_idx_map.items()}
    out_p250  = {k: np.zeros(len(ix), dtype=np.float64) for k, ix in eval_idx_map.items()}
    seed_stats = []

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = TabMR2(X_all.shape[1], k=32, d_block=448, n_blocks=3, dropout=0.38, use_apmoe=use_apmoe, mode=mode).to(DEV)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=2.8e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
        rng = np.random.default_rng(sd)

        for ep in range(n_ep):
            mod.train()
            batches = make_complete_cell_batches(fit_idx, batch_target=512, rng=rng)
            for bi_np in batches:
                bi = torch.from_numpy(bi_np).to(DEV, non_blocking=True)
                xb = X_gpu[bi].clone()
                if n_cont > 0:
                    xb[:, :n_cont] += 0.025 * torch.randn((xb.shape[0], n_cont), device=DEV)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oA, oS, oAuxC, oAuxB, ex = mod(xb, PAP_gpu[bi])
                lA = dual_scale_huber_loss(oA, yAz_gpu[bi], mA_gpu[bi], CID_gpu[bi], lam=lamA)
                lS = dual_scale_huber_loss(oS, ySz_gpu[bi], mS_gpu[bi], CID_gpu[bi], lam=lamS)
                # Aux continuous Huber + exact binary BCE!
                za_b = Z_gpu[bi][:, None, :].expand_as(oAuxC)
                ma_b = M_gpu[bi][:, None, :].expand_as(oAuxC)
                lAuxC = (F.huber_loss(oAuxC.float(), za_b, delta=1.5, reduction="none") * ma_b).sum() / ma_b.sum().clamp(min=1.0)
                yb_b = Yb_gpu[bi][:, None].expand_as(oAuxB)
                mb_b = Mb_gpu[bi][:, None].expand_as(oAuxB)
                lAuxB = (F.binary_cross_entropy_with_logits(oAuxB.float(), yb_b, reduction="none") * mb_b).sum() / mb_b.sum().clamp(min=1.0)
                loss = lA + lS + 0.20 * lAuxC + 0.15 * lAuxB

                if mode == "regime_moe":
                    gl = ex["g_logit"].float()
                    rt = R_tgt_gpu[bi][:, None].expand_as(gl)
                    rv = R_val_gpu[bi][:, None].expand_as(gl)
                    l_gate = (F.binary_cross_entropy_with_logits(gl, rt, reduction="none") * rv).sum() / rv.sum().clamp(min=1.0)
                    l_reg = 0.01 * (ex["d0"].float().pow(2).mean() + ex["d1"].float().pow(2).mean())
                    loss = loss + 0.05 * l_gate + l_reg
                elif mode == "regime_param_match":
                    l_reg = 0.01 * (ex["d0"].float().pow(2).mean() + ex["d1"].float().pow(2).mean())
                    loss = loss + l_reg
                elif mode == "bounded_hazard_detach":
                    l_surv = bounded_hazard_loss(ex["haz_logits"], W_haz_gpu[bi], V_haz_gpu[bi])
                    loss = loss + 1.0 * l_surv  # detached from backbone, full lr for head!
                elif mode == "bounded_hazard_joint":
                    l_surv = bounded_hazard_loss(ex["haz_logits"], W_haz_gpu[bi], V_haz_gpu[bi])
                    loss = loss + 0.03 * l_surv
                elif mode == "aft_fixed":
                    l_aft = lognormal_aft_loss_fixed(ex["aft_mu"], ex["aft_lsig"], S_log_gpu[bi], S_conf_gpu[bi], S_rc_gpu[bi])
                    loss = loss + 0.03 * l_aft

                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sch.step()

        mod.eval()
        with torch.no_grad():
            for k, ix in eval_idx_map.items():
                pA_k, pS_k, pEx_k, p250_k = [], [], [], []
                for i0 in range(0, len(ix), 2048):
                    bi = torch.from_numpy(ix[i0:i0+2048]).to(DEV)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        oA, oS, _, _, ex = mod(X_gpu[bi], PAP_gpu[bi])
                    pA_k.append((oA.float().mean(dim=1).cpu().numpy()) * sdA + muA)
                    pS_k.append((oS.float().mean(dim=1).cpu().numpy()) * sdS + muS)
                    if mode == "regime_moe":
                        pEx_k.append(torch.sigmoid(ex["g_logit"].float()).mean(dim=1).cpu().numpy())
                    elif mode in ("bounded_hazard_detach", "bounded_hazard_joint"):
                        ed, p250, _ = bounded_hazard_expected_cm(ex["haz_logits"])
                        pEx_k.append(ed.cpu().numpy())
                        p250_k.append(p250.cpu().numpy())
                    elif mode == "aft_fixed":
                        sig = torch.exp(ex["aft_lsig"].float().clamp(-2.5, 1.5))
                        # True Log-Normal median & mean readout!
                        pEx_k.append(torch.exp(ex["aft_mu"].float()).mean(dim=1).clamp(1.0, 350.0).cpu().numpy())
                out_A[k] += np.concatenate(pA_k) / len(seeds)
                out_S[k] += np.concatenate(pS_k) / len(seeds)
                if pEx_k:
                    out_extra[k] += np.concatenate(pEx_k) / len(seeds)
                if p250_k:
                    out_p250[k] += np.concatenate(p250_k) / len(seeds)

    return out_A, out_S, out_extra, out_p250

def run_fold80_and_full100(name, base_cols, lamA=0.0, lamS=0.0, use_teacher="raw", use_cnn=False,
                           use_apmoe=False, mode="base", run_fold80=True, run_full100=True, seeds=(42, 137, 2026)):
    """Executes strictly nested Fold80 (5x3=15 models + TRUE >=25km OOF) AND/OR Full100 (3 seeds on 26.7k)!"""
    results = {}
    if run_fold80:
        oof_A = np.zeros(int(tr_b.sum()), dtype=np.float64)
        oof_S = np.zeros(int(tr_b.sum()), dtype=np.float64)
        va_A  = np.zeros(int(va_m.sum()), dtype=np.float64)
        va_S  = np.zeros(int(va_m.sum()), dtype=np.float64)
        te_A  = np.zeros(int(te_m.sum()), dtype=np.float64)
        te_S  = np.zeros(int(te_m.sum()), dtype=np.float64)
        te_Ex = np.zeros(int(te_m.sum()), dtype=np.float64)
        te_250 = np.zeros(int(te_m.sum()), dtype=np.float64)
        cv_tr = cv5[tr_b]
        for F_out in range(5):
            fit_m = tr_b & (cv5 != F_out)
            recv_m = tr_b & (cv5 == F_out)
            ex_mat = build_fold_extras(f"outer_{F_out}", use_teacher=use_teacher, use_cnn=use_cnn, fit_mask=fit_m)
            oA, oS, oEx, o250 = fit_tabm_single_split(
                base_cols, ex_mat, fit_m, {"recv": recv_m, "va": va_m, "te": te_m},
                lamA=lamA, lamS=lamS, use_apmoe=use_apmoe, mode=mode, seeds=seeds, n_ep=32,
            )
            oof_A[cv_tr == F_out] = oA["recv"]
            oof_S[cv_tr == F_out] = oS["recv"]
            va_A += oA["va"] / 5.0; va_S += oS["va"] / 5.0
            te_A += oA["te"] / 5.0; te_S += oS["te"] / 5.0
            te_Ex += oEx["te"] / 5.0; te_250 += o250["te"] / 5.0
        ev = eval_model_all(f"{name}_Fold80", oof_A, oof_S, va_A, va_S, te_A, te_S, is_oof=True)
        results["Fold80"] = {"eval": ev, "tr_A": oof_A, "tr_S": oof_S, "va_A": va_A, "va_S": va_S, "te_A": te_A, "te_S": te_S, "te_Ex": te_Ex, "te_250": te_250}

    if run_full100:
        ex_mat = build_fold_extras("full100", use_teacher=use_teacher, use_cnn=use_cnn, fit_mask=tr_b)
        oA, oS, oEx, o250 = fit_tabm_single_split(
            base_cols, ex_mat, tr_b, {"tr": tr_b, "va": va_m, "te": te_m},
            lamA=lamA, lamS=lamS, use_apmoe=use_apmoe, mode=mode, seeds=seeds, n_ep=32,
        )
        ev = eval_model_all(f"{name}_Full100", oA["tr"], oS["tr"], oA["va"], oS["va"], oA["te"], oS["te"], is_oof=False)
        results["Full100"] = {"eval": ev, "tr_A": oA["tr"], "tr_S": oS["tr"], "va_A": oA["va"], "va_S": oS["va"], "te_A": oA["te"], "te_S": oS["te"], "te_Ex": oEx["te"], "te_250": o250["te"]}
    return results

# ==============================================================================
# PHASE 3: PRE-REGISTERED PAIRED GPU QUEUE (H0, H1, C1, BridgeS9, B1, B2, B3, T1, Purity!)
# ==============================================================================
print("\n=== [PHASE 3] Executing Codex Round-2 Pre-Registered Paired RTX 5090 Queue ===", flush=True)
ALL_RES = {}
LB_ROWS = []
PREDS_TR_A, PREDS_TR_S = {"profile_id": df.loc[tr_b, "profile_id"].values}, {"profile_id": df.loc[tr_b, "profile_id"].values}
PREDS_VA_A, PREDS_VA_S = {"profile_id": df.loc[va_m, "profile_id"].values}, {"profile_id": df.loc[va_m, "profile_id"].values}
PREDS_TE_A, PREDS_TE_S = {"profile_id": df.loc[te_m, "profile_id"].values}, {"profile_id": df.loc[te_m, "profile_id"].values}

def record_run(tag, res_dict):
    for subk, obj in res_dict.items():
        full_tag = f"{tag}_{subk}"
        ALL_RES[full_tag] = obj
        LB_ROWS.append(obj["eval"]["A"])
        LB_ROWS.append(obj["eval"]["S"])
        PREDS_TR_A[full_tag] = obj["tr_A"].astype(np.float32)
        PREDS_TR_S[full_tag] = obj["tr_S"].astype(np.float32)
        PREDS_VA_A[full_tag] = obj["va_A"].astype(np.float32)
        PREDS_VA_S[full_tag] = obj["va_S"].astype(np.float32)
        PREDS_TE_A[full_tag] = obj["te_A"].astype(np.float32)
        PREDS_TE_S[full_tag] = obj["te_S"].astype(np.float32)

C_CLEAN = tracks["S11R2_Full_Clean"]
C_S9    = tracks["S11R2_Full_WithS9OOB"]

# 1) H0: Clean PtHuber (lamA=0, lamS=0, NO Stage-9 OOF, NO quarantined LC, Clean Nested Teacher!)
record_run("H0_PtHuber", run_fold80_and_full100("H0_PtHuber", C_CLEAN, lamA=0.0, lamS=0.0, use_teacher="raw", use_cnn=False, use_apmoe=False))
# 2) H1: Clean DualScale-Huber (lamA=0.25, lamS=0.10)
record_run("H1_DSHuber_25_10", run_fold80_and_full100("H1_DSHuber_25_10", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False))
# 2b) Sensitivity check lamA=0.25, lamS=0.25 (Fold80 only for dev selection!)
record_run("H1s_DSHuber_25_25", run_fold80_and_full100("H1s_DSHuber_25_25", C_CLEAN, lamA=0.25, lamS=0.25, use_teacher="raw", use_cnn=False, use_apmoe=False, run_full100=False))
# 3) C1: H1 + Strictly Nested Clean 2D 0.1° CNN (NO geo3, ONLY cnn2d_A, cnn2d_S, has_patch!)
record_run("C1_H1_NestedCNN2D", run_fold80_and_full100("C1_H1_NestedCNN2D", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=True, use_apmoe=False))

# 4) Historical Bridge to R1 & Stage 10 (adds Stage-9 >=25km KSSL/Ap OOB + ApMoE!)
record_run("H0_BridgeS9", run_fold80_and_full100("H0_BridgeS9", C_S9, lamA=0.0, lamS=0.0, use_teacher="raw", use_cnn=False, use_apmoe=True, run_fold80=False))
record_run("H1_BridgeS9", run_fold80_and_full100("H1_BridgeS9", C_S9, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=True))
record_run("C1_BridgeS9", run_fold80_and_full100("C1_BridgeS9", C_S9, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=True, use_apmoe=True))

# 5) B1: S_RegimeMoE + Equal-Param Ungated Control (paired on H1 base!)
record_run("B1_RegimeMoE", run_fold80_and_full100("B1_RegimeMoE", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, mode="regime_moe"))
record_run("B1c_ParamMatch", run_fold80_and_full100("B1c_ParamMatch", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, mode="regime_param_match", run_fold80=False))

# 6) B2: S_BoundedHazard (25 discrete bins [1..250) + p_250) — Detach verify + Joint 0.03!
record_run("B2d_BoundedHaz_Detach", run_fold80_and_full100("B2d_BoundedHaz_Detach", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, mode="bounded_hazard_detach", run_fold80=False))
record_run("B2j_BoundedHaz_Joint003", run_fold80_and_full100("B2j_BoundedHaz_Joint003", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, mode="bounded_hazard_joint"))

# 7) B3: Fixed /K Log-Normal AFT control (w=0.03) — separates 32x bug from unbounded distribution!
record_run("B3_FixedAFT_003", run_fold80_and_full100("B3_FixedAFT_003", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, mode="aft_fixed", run_fold80=False))

# 8) T1: Teacher Calibration Ablation (NoTeacher vs RawNested vs FoldCalibrated+ECDF on H1!)
record_run("T1a_NoTeacher", run_fold80_and_full100("T1a_NoTeacher", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="none", use_cnn=False, use_apmoe=False, run_fold80=False))
record_run("T1b_CalTeacher_ECDF", run_fold80_and_full100("T1b_CalTeacher_ECDF", C_CLEAN, lamA=0.25, lamS=0.10, use_teacher="cal", use_cnn=False, use_apmoe=False, run_fold80=False))

# 9) Clean Purity Controls on EXACT H1 recipe (ZERO Stage-9 OOF, ZERO leaks!)
record_run("P1_PureExogenous", run_fold80_and_full100("P1_PureExogenous", tracks["S11R2_PureExogenous"], lamA=0.25, lamS=0.10, use_teacher="none", use_cnn=False, use_apmoe=False, run_fold80=False))
record_run("P2_GlobalUniform", run_fold80_and_full100("P2_GlobalUniform", tracks["S11R2_GlobalUniform"], lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, run_fold80=False))
record_run("P3_TrueNoCoords", run_fold80_and_full100("P3_TrueNoCoords", tracks["S11R2_TrueNoCoords"], lamA=0.25, lamS=0.10, use_teacher="raw", use_cnn=False, use_apmoe=False, run_fold80=False))

# ==============================================================================
# SPECIAL DIAGNOSTICS FOR B1 (RegimeMoE Brier) & B2/B3 (Modern Boundary & Censoring Calibration!)
# ==============================================================================
surv_diag = {}
# B1 RegimeMoE gate Brier by continent
g_te = ALL_RES["B1_RegimeMoE_Full100"]["te_Ex"]
m_g_te = R_val_all[te_m] > 0.5
y_g_te = R_tgt_all[te_m]
brier_all = float(brier_score_loss(y_g_te[m_g_te], np.clip(g_te[m_g_te], 1e-5, 1-1e-5)))
brier_cont = {}
te_cont = df.loc[te_m, "continent"].astype(str).to_numpy()
for cn in sorted(np.unique(te_cont)):
    mc = (te_cont == cn) & m_g_te
    if mc.sum() >= 15:
        brier_cont[cn] = {"n": int(mc.sum()), "rc_rate": round(float(y_g_te[mc].mean()), 3),
                          "pred_mean": round(float(g_te[mc].mean()), 3),
                          "brier": round(float(brier_score_loss(y_g_te[mc], np.clip(g_te[mc], 1e-5, 1-1e-5))), 4)}
surv_diag["B1_RegimeMoE_gate"] = {"overall_brier": round(brier_all, 4), "by_continent": brier_cont}

# B2 & B3 Modern Boundary & Right-Censored Lower-Bound Violation Audit!
te_mod_bot = sc.loc[te_m, "last_modern_bottom"].to_numpy(np.float64)
te_s_stat  = sc.loc[te_m, "S_status_r2"].to_numpy()
m_mod_conf = (te_s_stat == "confirmed_continuous") & np.isfinite(te_mod_bot)
m_mod_rc   = (te_s_stat == "right_censored") & np.isfinite(te_mod_bot)
m_mod_250  = (te_s_stat == "capped_250")
for btag in ["B2d_BoundedHaz_Detach_Full100", "B2j_BoundedHaz_Joint003_Full100", "B3_FixedAFT_003_Full100"]:
    ed = ALL_RES[btag]["te_Ex"]
    p250 = ALL_RES[btag]["te_250"]
    mae_c = float(np.mean(np.abs(ed[m_mod_conf] - np.minimum(te_mod_bot[m_mod_conf], 250.0))))
    bias_c = float(np.mean(ed[m_mod_conf] - np.minimum(te_mod_bot[m_mod_conf], 250.0)))
    r2_c  = float(r2_score(np.minimum(te_mod_bot[m_mod_conf], 250.0), ed[m_mod_conf]))
    rc_viol = float((ed[m_mod_rc] < te_mod_bot[m_mod_rc]).mean() * 100.0)
    surv_diag[btag] = {
        "mean_pred_cm": round(float(np.mean(ed)), 2),
        "conf_modern_MAE_cm": round(mae_c, 2),
        "conf_modern_bias_cm": round(bias_c, 2),
        "conf_modern_R2": round(r2_c, 4),
        "rc_lower_bound_viol_pct": round(rc_viol, 2),
        "mean_p250_all": round(float(np.mean(p250)), 4),
        "mean_p250_on_capped250": round(float(np.mean(p250[m_mod_250])), 4) if m_mod_250.sum() > 0 else np.nan,
    }
print(f"\n  [SURVIVAL & REGIME DIAGNOSTICS] {json.dumps(surv_diag, indent=2)}", flush=True)

# ==============================================================================
# PHASE 4: STRICTLY NESTED PRE-FILTERED [25, 600] km SPATIAL RK (±RK + PER-CONTINENT AUDIT!)
# ==============================================================================
print("\n=== [PHASE 4] Strictly Nested [25, 600] km Pre-Filtered Spatial RK (±RK & D-full->F Transfer!) ===", flush=True)

def spatial_kernel_rk(donor_xyz, donor_res, query_xyz, bw_km, p=1.5, c=0.5, k_max=64, max_km=600.0, min_km=25.0):
    """EXACT pre-filtered [25.00, 600.0] km distance-kernel residual smoother + diagnostics!"""
    tree = cKDTree(donor_xyz)
    chord_max = 2.0 * np.sin(max_km / (2.0 * EARTH_R))
    nbrs = tree.query_ball_point(query_xyz, r=chord_max)
    corr = np.zeros(len(query_xyz), dtype=np.float64)
    min_d = np.full(len(query_xyz), np.nan, dtype=np.float64)
    n_eff = np.zeros(len(query_xyz), dtype=np.float64)
    has_d = np.zeros(len(query_xyz), dtype=bool)
    for i, js in enumerate(nbrs):
        if not js:
            continue
        ja = np.asarray(js, dtype=np.int32)
        ch = np.linalg.norm(donor_xyz[ja] - query_xyz[i], axis=1)
        dkm = 2.0 * EARTH_R * np.arcsin(np.clip(ch / 2.0, 0.0, 1.0))
        ok = (dkm >= min_km) & (dkm <= max_km) & np.isfinite(donor_res[ja])
        if not ok.any():
            continue
        ja, dkm = ja[ok], dkm[ok]
        if len(ja) > k_max:
            sel = np.argpartition(dkm, k_max)[:k_max]
            ja, dkm = ja[sel], dkm[sel]
        w = np.exp(-((dkm / bw_km) ** p))
        sw = float(w.sum())
        if sw > 1e-12:
            corr[i] = float(np.dot(w, donor_res[ja]) / (sw + c))
            min_d[i] = float(np.min(dkm))
            n_eff[i] = float((sw * sw) / np.sum(w * w))
            has_d[i] = True
    return corr, min_d, n_eff, has_d

xyz_tr = xyz[tr_b]; xyz_va = xyz[va_m]; xyz_te = xyz[te_m]
cv_tr = cv5[tr_b]
RK_PARAMS = {"A": (160.0, 1.5, 0.5, 0.1984), "S": (50.0, 1.5, 0.5, 0.1234)}
rk_report = {}

for base_tag in ["H0_PtHuber", "H1_DSHuber_25_10", "C1_H1_NestedCNN2D", "H1_BridgeS9", "C1_BridgeS9"]:
    f80 = ALL_RES[f"{base_tag}_Fold80"]
    f100 = ALL_RES[f"{base_tag}_Full100"]

    # Compute strictly out-of-fold RK on Fold80 (donor for fold F strictly from D = train \ F, >=25km GUARANTEED!)
    oof_rk_A, oof_rk_S = f80["tr_A"].copy(), f80["tr_S"].copy()
    va_rk_A, va_rk_S   = f80["va_A"].copy(), f80["va_S"].copy()
    te_rk_A, te_rk_S   = f80["te_A"].copy(), f80["te_S"].copy()
    f100_va_rk_A, f100_va_rk_S = f100["va_A"].copy(), f100["va_S"].copy()
    f100_te_rk_A, f100_te_rk_S = f100["te_A"].copy(), f100["te_S"].copy()

    rk_report[base_tag] = {}
    for tgt, yt_all, oof_p, va_p, te_p, f100_va_p, f100_te_p, out_oof, out_va, out_te, out_f100_va, out_f100_te in [
        ("A", yA_raw, f80["tr_A"], f80["va_A"], f80["te_A"], f100["va_A"], f100["te_A"], oof_rk_A, va_rk_A, te_rk_A, f100_va_rk_A, f100_te_rk_A),
        ("S", yS_raw, f80["tr_S"], f80["va_S"], f80["te_S"], f100["va_S"], f100["te_S"], oof_rk_S, va_rk_S, te_rk_S, f100_va_rk_S, f100_te_rk_S),
    ]:
        bw, p_exp, c_shr, alp_r1 = RK_PARAMS[tgt]
        res_oof_tr = yt_all[tr_b] - oof_p
        # 1) Strictly nested OOF correction on train (fold F uses ONLY D = train \ F!)
        c_oof = np.zeros(len(oof_p), dtype=np.float64)
        for F_out in range(5):
            mF = (cv_tr == F_out); mD = ~mF
            cF, _, _, _ = spatial_kernel_rk(xyz_tr[mD], res_oof_tr[mD], xyz_tr[mF], bw_km=bw, p=p_exp, c=c_shr)
            c_oof[mF] = cF
        # 2) Fit optimal nested alpha strictly on train OOF (grid check vs fixed R1 alpha!)
        ok_t = np.isfinite(yt_all[tr_b])
        alphas_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60, 0.80]
        best_a_oof, best_r_oof = 0.0, -1e9
        for a_try in alphas_grid:
            r_try = float(r2_score(yt_all[tr_b][ok_t], oof_p[ok_t] + a_try * c_oof[ok_t]))
            if r_try > best_r_oof:
                best_r_oof, best_a_oof = r_try, a_try
        # Also evaluate fixed R1 alpha AND nested-OOF alpha!
        c_va, _, _, _ = spatial_kernel_rk(xyz_tr, res_oof_tr, xyz_va, bw_km=bw, p=p_exp, c=c_shr)
        c_te, md_te, neff_te, hd_te = spatial_kernel_rk(xyz_tr, res_oof_tr, xyz_te, bw_km=bw, p=p_exp, c=c_shr)

        # Use nested-OOF optimal alpha (strictly chosen on train OOF — zero val/test peeking!)
        alp_use = best_a_oof
        out_oof[:] = oof_p + alp_use * c_oof
        out_va[:]  = va_p  + alp_use * c_va
        out_te[:]  = te_p  + alp_use * c_te
        out_f100_va[:] = f100_va_p + alp_use * c_va
        out_f100_te[:] = f100_te_p + alp_use * c_te

        # Per-continent RK diagnostics on test!
        cont_diag = {}
        yt_te = yt_all[te_m]
        for cn in sorted(np.unique(te_cont)):
            mc = (te_cont == cn) & np.isfinite(yt_te)
            if mc.sum() < 15:
                continue
            r_bef = float(r2_score(yt_te[mc], te_p[mc]))
            r_aft = float(r2_score(yt_te[mc], out_te[mc]))
            b_bef = float(np.mean(te_p[mc] - yt_te[mc]))
            b_aft = float(np.mean(out_te[mc] - yt_te[mc]))
            cont_diag[cn] = {
                "n": int(mc.sum()),
                "donor_cov_pct": round(float(hd_te[mc].mean() * 100), 1),
                "med_min_km": round(float(np.nanmedian(md_te[mc])), 1) if hd_te[mc].any() else np.nan,
                "med_n_eff": round(float(np.median(neff_te[mc & hd_te])), 2) if (mc & hd_te).any() else 0.0,
                "ptR2_bef": round(r_bef, 4), "ptR2_aft": round(r_aft, 4), "d_ptR2": round(r_aft - r_bef, 4),
                "bias_bef": round(b_bef, 2), "bias_aft": round(b_aft, 2),
            }
        rk_report[base_tag][tgt] = {
            "bw_km": bw, "alpha_r1_fixed": alp_r1, "alpha_oof_opt": alp_use,
            "oof_ptR2_bef": round(float(r2_score(yt_all[tr_b][ok_t], oof_p[ok_t])), 4),
            "oof_ptR2_aft": round(best_r_oof, 4),
            "r1_fixed_te_ptR2": round(float(r2_score(yt_te, te_p + alp_r1 * c_te)), 4),
            "oof_opt_te_ptR2": round(float(r2_score(yt_te, out_te)), 4),
            "per_continent": cont_diag,
        }

    # Record Fold80+RK and Full100+RK!
    ev_f80_rk = eval_model_all(f"{base_tag}_Fold80_RK", oof_rk_A, oof_rk_S, va_rk_A, va_rk_S, te_rk_A, te_rk_S, is_oof=True)
    ev_f100_rk = eval_model_all(f"{base_tag}_Full100_RK", f100["tr_A"], f100["tr_S"], f100_va_rk_A, f100_va_rk_S, f100_te_rk_A, f100_te_rk_S, is_oof=False)
    record_run(f"{base_tag}_RK", {
        "Fold80": {"eval": ev_f80_rk, "tr_A": oof_rk_A, "tr_S": oof_rk_S, "va_A": va_rk_A, "va_S": va_rk_S, "te_A": te_rk_A, "te_S": te_rk_S},
        "Full100": {"eval": ev_f100_rk, "tr_A": f100["tr_A"], "tr_S": f100["tr_S"], "va_A": f100_va_rk_A, "va_S": f100_va_rk_S, "te_A": f100_te_rk_A, "te_S": f100_te_rk_S},
    })

# ==============================================================================
# PHASE 5: FIXED SINGLE-BLOCK 2,500x PAIRED BOOTSTRAP + SENSITIVITY SUITE!
# ==============================================================================
print("\n=== [PHASE 5] Fixed Single-Block 2,500x Paired Bootstrap CIs & Sensitivity Audit ===", flush=True)
te_cells = cell_str[te_m]
boot_pairs = [
    ("H1_vs_H0_Fold80",          "H1_DSHuber_25_10_Fold80",         "H0_PtHuber_Fold80"),
    ("H1_vs_H0_Full100",         "H1_DSHuber_25_10_Full100",        "H0_PtHuber_Full100"),
    ("C1_vs_H1_Fold80",          "C1_H1_NestedCNN2D_Fold80",        "H1_DSHuber_25_10_Fold80"),
    ("C1_vs_H1_Full100",         "C1_H1_NestedCNN2D_Full100",       "H1_DSHuber_25_10_Full100"),
    ("H0RK_vs_H0_Fold80",        "H0_PtHuber_RK_Fold80",            "H0_PtHuber_Fold80"),
    ("H1RK_vs_H1_Fold80",        "H1_DSHuber_25_10_RK_Fold80",      "H1_DSHuber_25_10_Fold80"),
    ("C1RK_vs_H0_Fold80",        "C1_H1_NestedCNN2D_RK_Fold80",     "H0_PtHuber_Fold80"),
    ("C1BridgeRK_vs_H0Bridge",   "C1_BridgeS9_RK_Full100",          "H0_BridgeS9_Full100"),
    ("B1MoE_vs_H1_Full100",      "B1_RegimeMoE_Full100",            "H1_DSHuber_25_10_Full100"),
    ("B1MoE_vs_ParamMatch",      "B1_RegimeMoE_Full100",            "B1c_ParamMatch_Full100"),
    ("B2Joint_vs_H1_Full100",    "B2j_BoundedHaz_Joint003_Full100", "H1_DSHuber_25_10_Full100"),
    ("B3FixAFT_vs_H1_Full100",   "B3_FixedAFT_003_Full100",         "H1_DSHuber_25_10_Full100"),
    ("T1Raw_vs_NoTeach",         "H1_DSHuber_25_10_Full100",        "T1a_NoTeacher_Full100"),
    ("T1Cal_vs_RawTeach",        "T1b_CalTeacher_ECDF_Full100",     "H1_DSHuber_25_10_Full100"),
]
boot_results = {}
for pname, cand, ref in boot_pairs:
    if cand in ALL_RES and ref in ALL_RES:
        bA = paired_singleblock_bootstrap(yA_raw[te_m], ALL_RES[cand]["te_A"], ALL_RES[ref]["te_A"], te_cells, boot_blk_te)
        bS = paired_singleblock_bootstrap(yS_raw[te_m], ALL_RES[cand]["te_S"], ALL_RES[ref]["te_S"], te_cells, boot_blk_te)
        boot_results[pname] = {"A": bA, "S": bS}
        print(f"  [{pname:26s}] A Δpt={bA['pt']['delta_mean']:+.4f} {bA['pt']['delta_ci95']} P={bA['pt']['P_gt_0']:.3f} | "
              f"Δ0.1T={bA['true01']['delta_mean']:+.4f} {bA['true01']['delta_ci95']} P={bA['true01']['P_gt_0']:.3f} || "
              f"S Δ0.1T={bS['true01']['delta_mean']:+.4f} {bS['true01']['delta_ci95']} P={bS['true01']['P_gt_0']:.3f}", flush=True)

# Leave-out-largest-block & per-continent sensitivity for top models!
blk_counts = pd.Series(boot_blk_te).value_counts()
largest_blk = int(blk_counts.index[0])
m_no_big = boot_blk_te != largest_blk
sens_top = {}
for top_tag in ["H0_PtHuber_Fold80", "H1_DSHuber_25_10_Fold80", "C1_H1_NestedCNN2D_Fold80", "C1_H1_NestedCNN2D_RK_Fold80", "C1_BridgeS9_RK_Full100"]:
    sens_top[top_tag] = {}
    for tgt, yt_te, pt_te in [("A", yA_raw[te_m], ALL_RES[top_tag]["te_A"]), ("S", yS_raw[te_m], ALL_RES[top_tag]["te_S"])]:
        rw_nb, tw_nb, _, _, _ = eval_01_metrics(yt_te[m_no_big], pt_te[m_no_big], te_cells[m_no_big])
        by_c = {}
        for cn in sorted(np.unique(te_cont)):
            mc = te_cont == cn
            if mc.sum() >= 25:
                rwc, twc, _, _, _ = eval_01_metrics(yt_te[mc], pt_te[mc], te_cells[mc])
                by_c[cn] = {"n": int(mc.sum()), "ptR2": round(float(r2_score(yt_te[mc], pt_te[mc])), 4), "raw01": round(rwc, 4), "true01": round(twc, 4) if np.isfinite(twc) else np.nan}
        sens_top[top_tag][tgt] = {
            "leave_out_largest_blk_n": int(blk_counts.iloc[0]),
            "no_largest_ptR2": round(float(r2_score(yt_te[m_no_big], pt_te[m_no_big])), 4),
            "no_largest_01raw": round(rw_nb, 4), "no_largest_01TRUE": round(tw_nb, 4),
            "by_continent": by_c,
        }

# Save ALL outputs cleanly to disk!
lb_df = pd.DataFrame(LB_ROWS)
lb_df.to_csv(RES / "s11_r2_round2_leaderboard.csv", index=False)
pd.DataFrame(PREDS_TR_A).to_parquet(RES / "s11_r2_preds_tr_A.parquet", index=False)
pd.DataFrame(PREDS_TR_S).to_parquet(RES / "s11_r2_preds_tr_S.parquet", index=False)
pd.DataFrame(PREDS_VA_A).to_parquet(RES / "s11_r2_preds_va_A.parquet", index=False)
pd.DataFrame(PREDS_VA_S).to_parquet(RES / "s11_r2_preds_va_S.parquet", index=False)
pd.DataFrame(PREDS_TE_A).to_parquet(RES / "s11_r2_preds_te_A.parquet", index=False)
pd.DataFrame(PREDS_TE_S).to_parquet(RES / "s11_r2_preds_te_S.parquet", index=False)

summary_json = {
    "elapsed_s": round(time.time() - t0, 1),
    "teacher_diagnostics": teach_diag,
    "survival_and_regime_diagnostics": surv_diag,
    "rk_diagnostics": rk_report,
    "paired_bootstrap_2500x": boot_results,
    "sensitivity_audit": sens_top,
}
(RES / "s11_r2_round2_diagnostics.json").write_text(json.dumps(summary_json, indent=2, default=float))
print(f"\nDONE S11-R2-3C COMPLETE CODEX ROUND-2 GPU SUITE in {time.time()-t0:.1f}s!", flush=True)
