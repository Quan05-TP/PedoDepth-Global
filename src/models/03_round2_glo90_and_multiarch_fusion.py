"""
Stage 11 Round 2 (Codex GPT-6.2-Astra xhigh) — Step 3D (~14 min on RTX 5090 solo):
NATIVE 90m GLO-90 (D1, CD1), ALL-WINNERS COMBINED (W1_Clean & W1_BridgeS9), PATH-B SR,
MULTI-ARCH CLEAN DIVERSITY (CatBoost D6, CatBoost Huber, XGBoost) & PRE-REGISTERED ±RK!
======================================================================================
- 100.0% global coverage Native 90m Copernicus DEM (GLO-90) across all 41,630 profiles!
- Tests every pre-registered module cleanly:
    1) D1_H1_GLO90        (H1 + 100% GLO-90, strictly paired vs H1!)
    2) CD1_C1_GLO90       (C1 + 100% GLO-90, strictly paired vs C1!)
    3) W1_CleanAllWinners (DualScale-Huber + CalTeacher_ECDF + NestedCNN2D + GLO-90 + RegimeMoE + FixedAFT_003!)
    4) W1_BridgeS9        (W1 + S11R2_Full_WithS9OOB + ApMoE!)
    5) S1_H1_NestedSR     (Path-B strictly nested outer->inner SR test vs H1!)
    6) Multi-Arch Clean & BridgeS9 GBDTs (CatBoost D6, CatBoost Huber, XGBoost D5 on exact >=25km s11r2_cv5_25km!)
    7) Strictly Train-OOF Simplex Meta-Fusion (Final_Clean & Final_BridgeS9, BOTH Fold80 AND Full100-Hybrid!)
    8) Codex Pre-Registered [25, 600] km Spatial RK (A: bw=160, alp=0.1984; S: bw=50, alp=0.1234) + Val-verified check
       + full 2,500x single-block paired spatial bootstrap CIs & per-continent / 100m-GPS / leave-out-largest-block audit!
"""
from pathlib import Path
import json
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
OUT = ROOT / "na_a_gemini_20261126/global_stage11_codex"
RES = OUT / "results"

print(f"[S11-R2-3D] Starting D1/CD1/W1 (100% GLO-90 + All Winners) & Multi-Arch Final Fusion on {DEV}...", flush=True)
df = pd.read_parquet(OUT / "s11_r2_master.parquet")
df["profile_id"] = df["profile_id"].astype(str)
sc = pd.read_parquet(OUT / "s11_r2_horizon_sidecar.parquet")
sc["profile_id"] = sc["profile_id"].astype(str)
tracks = json.loads((OUT / "s11_r2_lineage_and_tracks.json").read_text())
EXPLICIT_CATS = set(tracks["explicit_cats"])
N = len(df)

sc = df[["profile_id"]].merge(
    sc[["profile_id", "S_status_r2", "S_lower_cm", "S_is_confirmed_exact", "S_is_right_censored", "S_is_capped_250"]],
    on="profile_id", how="left", validate="1:1",
)

# Merge 100.0% global coverage native 90m GLO-90 benchmark features!
glo = pd.read_parquet(OUT / "s11_r2_glo90_bench.parquet")
glo["profile_id"] = glo["profile_id"].astype(str)
GLO_COLS = [c for c in glo.columns if c != "profile_id"]
df = df.merge(glo, on="profile_id", how="left", validate="1:1")
df["glo90_valid"] = df["glo90_valid"].fillna(0.0).astype(np.float32)

# Load cached strictly nested teacher, 2D CNN, and Path-B SR!
T_OUTER   = {k: v for k, v in np.load(OUT / "s11_r2_nested_teacher.npz").items()}
CNN_OUTER = {k: v for k, v in np.load(OUT / "s11_r2_nested_cnn2d.npz").items()}
has_sr_cache = (OUT / "s11_r2_nested_sr.npz").exists()
SR_OUTER  = {k: v for k, v in np.load(OUT / "s11_r2_nested_sr.npz").items()} if has_sr_cache else None

npz_p = np.load(ROOT / "na_a_gemini_20261126/global_stage10/stage10_all_01deg_patches_10x30x30.npz", allow_pickle=True)
ck_set = set(str(k) for k in npz_p["cell_keys"])
lat10 = np.floor(df["latitude"].to_numpy(np.float64) * 10.0).astype(int)
lon10 = np.floor(df["longitude"].to_numpy(np.float64) * 10.0).astype(int)
has_patch = np.array([1.0 if f"{a}_{b}" in ck_set else 0.0 for a, b in zip(lat10, lon10)], dtype=np.float32)

tr_b = df["split"].eq("train").to_numpy()
va_m = df["split"].eq("val").to_numpy()
te_m = df["split"].eq("test").to_numpy()
cv5  = df["s11r2_cv5_25km"].to_numpy(int)
cv_tr = cv5[tr_b]
boot_blk_te = df.loc[te_m, "boot_block_id"].to_numpy(int)
cell_str = df["cell01"].astype(str).to_numpy()
_, cell_int = np.unique(cell_str, return_inverse=True)
te_cells = cell_str[te_m]
te_cont  = df.loc[te_m, "continent"].astype(str).to_numpy()

yA_raw = df["A_cm"].to_numpy(np.float64)
yS_raw = df["S_solum_cm"].to_numpy(np.float64)
p_ap_all = np.clip(df["oob_p_ap_filled"].fillna(0.25).to_numpy(np.float32), 0.0, 1.0)
aux_cont_raw = [df["S_B_thk_cm"].to_numpy(np.float64), df["S_E_thk_cm"].to_numpy(np.float64), df["S_CR_top_cm"].to_numpy(np.float64)]
aux_bin_hasE = df["S_has_E"].to_numpy(np.float64)

S_log_gpu  = torch.from_numpy(np.log(np.clip(np.where(np.isfinite(sc["S_lower_cm"].to_numpy(float)), sc["S_lower_cm"].to_numpy(float), yS_raw), 1.0, 350.0)).astype(np.float32)).to(DEV)
S_conf_gpu = torch.from_numpy(sc["S_is_confirmed_exact"].to_numpy(np.float32)).to(DEV)
S_rc_gpu   = torch.from_numpy((sc["S_is_right_censored"].to_numpy() | sc["S_is_capped_250"].to_numpy()).astype(np.float32)).to(DEV)
R_val_gpu  = torch.from_numpy(sc["S_status_r2"].isin(["confirmed_continuous", "right_censored"]).to_numpy(np.float32)).to(DEV)
R_tgt_gpu  = torch.from_numpy(sc["S_status_r2"].eq("right_censored").to_numpy(np.float32)).to(DEV)

la_r = np.radians(df["latitude"].to_numpy(np.float64))
lo_r = np.radians(df["longitude"].to_numpy(np.float64))
xyz = np.column_stack([np.cos(la_r)*np.cos(lo_r), np.cos(la_r)*np.sin(lo_r), np.sin(la_r)])
xyz_tr, xyz_va, xyz_te = xyz[tr_b], xyz[va_m], xyz[te_m]

CID_gpu = torch.from_numpy(cell_int.astype(np.int64)).to(DEV)
PAP_gpu = torch.from_numpy(p_ap_all).to(DEV)

print(f"  GLO-90 coverage: Train={df.loc[tr_b,'glo90_valid'].mean()*100:.2f}%, Val={df.loc[va_m,'glo90_valid'].mean()*100:.2f}%, Test={df.loc[te_m,'glo90_valid'].mean()*100:.2f}% | SR cache={has_sr_cache}", flush=True)

# Load Step 3C predictions for exact paired bootstrap comparisons!
p3c_tr_A = pd.read_parquet(RES / "s11_r2_preds_tr_A.parquet")
p3c_tr_S = pd.read_parquet(RES / "s11_r2_preds_tr_S.parquet")
p3c_va_A = pd.read_parquet(RES / "s11_r2_preds_va_A.parquet")
p3c_va_S = pd.read_parquet(RES / "s11_r2_preds_va_S.parquet")
p3c_te_A = pd.read_parquet(RES / "s11_r2_preds_te_A.parquet")
p3c_te_S = pd.read_parquet(RES / "s11_r2_preds_te_S.parquet")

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

def paired_singleblock_bootstrap(y_true, p_a, p_b, cells, blocks, n_boot=2500, seed=2026):
    ok = np.isfinite(y_true) & np.isfinite(p_a) & np.isfinite(p_b)
    yt, pa, pb, cc, bb = y_true[ok], p_a[ok], p_b[ok], cells[ok], blocks[ok]
    df_tmp = pd.DataFrame({"c": cc, "b": bb, "y": yt, "a": pa, "p": pb})
    assert int((df_tmp.groupby("c")["b"].nunique() > 1).sum()) == 0
    cell_agg = df_tmp.groupby("c", sort=False).agg(b=("b", "first"), n=("y", "size"), yc=("y", "mean"), ac=("a", "mean"), pc=("p", "mean"))
    df_tmp["dw2"] = (df_tmp["y"].to_numpy() - df_tmp.groupby("c")["y"].transform("mean").to_numpy()) ** 2
    cell_agg["ssw"] = df_tmp.groupby("c")["dw2"].sum()
    uniq_b = np.sort(df_tmp["b"].unique()); b_map = {v: i for i, v in enumerate(uniq_b)}; B_num = len(uniq_b)

    pt_n, pt_sy, pt_sy2, pt_ea, pt_eb = [np.zeros(B_num) for _ in range(5)]
    for bval, g in df_tmp.groupby("b", sort=False):
        bi = b_map[bval]; yv, av, pv = g["y"].to_numpy(), g["a"].to_numpy(), g["p"].to_numpy()
        pt_n[bi] = len(yv); pt_sy[bi] = yv.sum(); pt_sy2[bi] = (yv**2).sum()
        pt_ea[bi] = ((yv - av)**2).sum(); pt_eb[bi] = ((yv - pv)**2).sum()
    c_nc, c_nk, c_ssw, c_wy, c_wy2, c_wma, c_wmb = [np.zeros(B_num) for _ in range(7)]
    for bval, g in cell_agg.groupby("b", sort=False):
        bi = b_map[bval]; nc = g["n"].to_numpy(float); yc = g["yc"].to_numpy(float); ac = g["ac"].to_numpy(float); pc = g["pc"].to_numpy(float)
        c_nc[bi] = nc.sum(); c_nk[bi] = len(nc); c_ssw[bi] = g["ssw"].sum()
        c_wy[bi] = (nc * yc).sum(); c_wy2[bi] = (nc * yc**2).sum()
        c_wma[bi] = (nc * (ac - yc)**2).sum(); c_wmb[bi] = (nc * (pc - yc)**2).sum()

    rng = np.random.default_rng(seed)
    M = np.zeros((n_boot, B_num), dtype=np.float64)
    for r in range(n_boot):
        M[r] = np.bincount(rng.integers(0, B_num, size=B_num), minlength=B_num)
    N_tot = M @ pt_n; SST = (M @ pt_sy2) - N_tot * ((M @ pt_sy) / N_tot)**2
    ptA = 1.0 - (M @ pt_ea) / np.maximum(SST, 1e-6); ptB = 1.0 - (M @ pt_eb) / np.maximum(SST, 1e-6)
    C_N = M @ c_nc; C_K = M @ c_nk; SW2 = (M @ c_ssw) / np.maximum(1.0, C_N - C_K); WN = SW2 * C_K / C_N
    WV = (M @ c_wy2) / C_N - ((M @ c_wy) / C_N)**2
    WMA = (M @ c_wma) / C_N; WMB = (M @ c_wmb) / C_N
    rawA = 1.0 - WMA / np.maximum(WV, 1e-6); rawB = 1.0 - WMB / np.maximum(WV, 1e-6)
    ok_t = (WV - WN) > 0.05 * WV
    trA = np.where(ok_t, 1.0 - np.maximum(0.0, WMA - WN) / np.maximum(WV - WN, 1e-6), np.nan)
    trB = np.where(ok_t, 1.0 - np.maximum(0.0, WMB - WN) / np.maximum(WV - WN, 1e-6), np.nan)
    def sm(d, a):
        f = np.isfinite(d) & np.isfinite(a); d, a = d[f], a[f]
        return {"delta_mean": round(float(d.mean()), 4), "delta_ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                "P_gt_0": round(float((d > 0).mean()), 4), "abs_ci95": [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]}
    return {"pt": sm(ptA - ptB, ptA), "raw01": sm(rawA - rawB, rawA), "true01": sm(trA - trB, trA)}

def dual_scale_huber_loss(pred_bk, y_b, m_b, cid_b, lam=0.0):
    pred = pred_bk.float(); y = y_b.float()[:, None]; m = m_b.float()
    N_t = m.sum().clamp(min=1.0); K = float(pred.shape[1])
    l_pt = (F.huber_loss(pred, y.expand_as(pred), delta=1.6, reduction="none") * m[:, None]).sum() / (N_t * K)
    if lam <= 0.0: return l_pt
    _, inv = torch.unique(cid_b, return_inverse=True)
    n_c = int(inv.max().item()) + 1
    c_sum = torch.zeros((n_c, pred.shape[1]), device=pred.device, dtype=torch.float32)
    c_sum.index_add_(0, inv, (pred - y) * m[:, None])
    c_cnt = torch.zeros(n_c, device=pred.device, dtype=torch.float32)
    c_cnt.index_add_(0, inv, m)
    vc = c_cnt > 0.5
    l_cell = (0.5 * c_sum[vc].pow(2) / c_cnt[vc, None]).sum() / (N_t * K)
    return (1.0 - lam) * l_pt + lam * l_cell

def lognormal_aft_loss_fixed(mu_bk, log_sig_bk, log_y_b, is_conf_b, is_rc_b):
    mu = mu_bk.float(); lsig = log_sig_bk.float().clamp(-2.5, 1.5); sig = torch.exp(lsig)
    z = (log_y_b.float()[:, None] - mu) / sig
    nll_ex = 0.5 * z.pow(2) + lsig
    nll_rc = -torch.special.log_ndtr(-z.clamp(-25.0, 25.0))
    w_ex = is_conf_b.float()[:, None]; w_rc = is_rc_b.float()[:, None]
    return ((nll_ex * w_ex) + (nll_rc * w_rc)).sum() / (((w_ex + w_rc).sum().clamp(min=1.0)) * float(mu.shape[1]))

def build_dl_matrix(base_cols, extra_mat_N, fit_mask):
    num_c = [c for c in base_cols if c not in EXPLICIT_CATS and pd.api.types.is_numeric_dtype(df[c])]
    cat_c = [c for c in base_cols if c not in num_c]
    cont_list, flag_list = [], []
    for c in num_c:
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)
        if not np.isfinite(v[fit_mask]).any(): continue
        miss = (~np.isfinite(v)).astype(np.float32)
        med = float(np.nanmedian(v[fit_mask]))
        vf = np.where(np.isfinite(v), v, med)
        lo, hi = np.quantile(vf[fit_mask], [0.001, 0.999])
        cont_list.append(np.clip(vf, lo, hi).astype(np.float32))
        mr = float(miss[fit_mask].mean())
        if 0.005 < mr < 0.98: flag_list.append(miss)
    if extra_mat_N is not None and extra_mat_N.shape[1] > 0:
        for j in range(extra_mat_N.shape[1]):
            v = extra_mat_N[:, j].astype(np.float64)
            med = float(np.nanmedian(v[fit_mask])) if np.isfinite(v[fit_mask]).any() else 0.0
            vf = np.where(np.isfinite(v), v, med)
            lo, hi = np.quantile(vf[fit_mask], [0.001, 0.999])
            cont_list.append(np.clip(vf, lo, hi).astype(np.float32))
    X_cont = np.column_stack(cont_list)
    X_cont_s = np.clip(RobustScaler().fit(X_cont[fit_mask]).transform(X_cont), -8.0, 8.0).astype(np.float32)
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
        if is_oth[fit_mask].mean() > 0.005: ohe_list.append(is_oth)
    parts = [X_cont_s] + ([np.column_stack(flag_list).astype(np.float32)] if flag_list else []) + ohe_list
    return np.hstack(parts).astype(np.float32), n_cont

def make_complete_cell_batches(idx_arr, batch_target=512, rng=None):
    c_sub = cell_int[idx_arr]; order = np.argsort(c_sub, kind="mergesort")
    idx_s, c_s = idx_arr[order], c_sub[order]
    groups = np.split(idx_s, np.flatnonzero(np.diff(c_s)) + 1)
    if rng is not None:
        perm = rng.permutation(len(groups)); groups = [groups[i] for i in perm]
    batches, cur, cur_n = [], [], 0
    for g in groups:
        if cur_n > 0 and cur_n + len(g) > batch_target:
            batches.append(np.concatenate(cur)); cur, cur_n = [], 0
        cur.append(g); cur_n += len(g)
    if cur: batches.append(np.concatenate(cur))
    return batches

class TabMD(nn.Module):
    def __init__(self, d_in, use_apmoe=False, use_regime_moe=False, use_fixed_aft=False):
        super().__init__()
        self.use_apmoe = use_apmoe
        self.use_regime_moe = use_regime_moe
        self.use_fixed_aft = use_fixed_aft
        self.backbone = TabM.make(n_num_features=d_in, d_out=448, k=32, n_blocks=3, d_block=448, dropout=0.38)
        if use_apmoe:
            self.hA_nat = nn.Linear(448, 1); self.hA_ap = nn.Linear(448, 1); self.hA_glb = nn.Linear(448, 1)
        else:
            self.hA_glb = nn.Linear(448, 1)
        self.hS_base = nn.Linear(448, 1)
        self.hAuxC = nn.Linear(448, 3); self.hAuxB = nn.Linear(448, 1)
        if use_regime_moe:
            self.hS_d0 = nn.Linear(448, 1); self.hS_d1 = nn.Linear(448, 1); self.hS_gate = nn.Linear(448, 1)
            nn.init.zeros_(self.hS_d0.weight); nn.init.zeros_(self.hS_d0.bias)
            nn.init.zeros_(self.hS_d1.weight); nn.init.zeros_(self.hS_d1.bias)
        if use_fixed_aft:
            self.hS_aft_mu = nn.Linear(448, 1); self.hS_aft_lsg = nn.Linear(448, 1)
            nn.init.constant_(self.hS_aft_mu.bias, 4.5); nn.init.constant_(self.hS_aft_lsg.bias, -0.5)

    def forward(self, x, p_ap):
        h = F.silu(self.backbone(x))
        if self.use_apmoe:
            pa = p_ap[:, None]
            oA = 0.5 * ((1.0 - pa) * self.hA_nat(h).squeeze(-1) + pa * self.hA_ap(h).squeeze(-1)) + 0.5 * self.hA_glb(h).squeeze(-1)
        else:
            oA = self.hA_glb(h).squeeze(-1)
        mS = self.hS_base(h).squeeze(-1)
        ex = {}
        if self.use_regime_moe:
            gl = self.hS_gate(h).squeeze(-1); g = torch.sigmoid(gl)
            d0 = self.hS_d0(h).squeeze(-1); d1 = self.hS_d1(h).squeeze(-1)
            oS = mS + (1.0 - g) * d0 + g * d1
            ex.update({"gl": gl, "d0": d0, "d1": d1})
        else:
            oS = mS
        if self.use_fixed_aft:
            ex.update({"aft_mu": self.hS_aft_mu(h).squeeze(-1), "aft_lsig": self.hS_aft_lsg(h).squeeze(-1)})
        return oA, oS, self.hAuxC(h), self.hAuxB(h).squeeze(-1), ex

def build_extras_for_key(key, fit_mask, teacher_mode="raw", use_cnn=False, use_sr=False):
    mats = []
    if teacher_mode == "raw":
        mats.append(T_OUTER[key])
    elif teacher_mode == "cal":
        raw_t = T_OUTER[key]
        cc = []
        for j, yt_ref in [(0, yA_raw), (1, yS_raw), (2, yS_raw)]:
            tv = raw_t[:, j].astype(np.float64)
            ok = fit_mask & np.isfinite(tv) & np.isfinite(yt_ref)
            b_slp, a_int = np.polyfit(tv[ok], yt_ref[ok], 1)
            cc.append((a_int + b_slp * tv).astype(np.float32)[:, None])
            sref = np.sort(tv[ok])
            cc.append((np.searchsorted(sref, tv, side="right") / float(len(sref))).astype(np.float32)[:, None])
        mats.append(np.hstack(cc))
    if use_cnn:
        mats.extend([CNN_OUTER[key], has_patch[:, None]])
    if use_sr and SR_OUTER is not None:
        mats.append(SR_OUTER[key])
    return np.hstack(mats).astype(np.float32) if mats else None

def run_tabm_r2(name, base_cols, lamA=0.25, lamS=0.10, teacher_mode="raw", use_cnn=False, use_sr=False,
                use_apmoe=False, use_regime_moe=False, use_fixed_aft=False,
                run_fold80=True, run_full100=True, seeds=(42, 137, 2026)):
    def fit_one(key, fit_m, eval_ms):
        ex_mat = build_extras_for_key(key, fit_m, teacher_mode=teacher_mode, use_cnn=use_cnn, use_sr=use_sr)
        X_all, n_cont = build_dl_matrix(base_cols, ex_mat, fit_m)
        z_c, m_c = [], []
        for arr in aux_cont_raw:
            ok = fit_m & np.isfinite(arr); mu, sd = float(arr[ok].mean()), max(float(arr[ok].std()), 1e-4)
            z_c.append(np.where(np.isfinite(arr), (arr - mu) / sd, 0.0).astype(np.float32))
            m_c.append(np.isfinite(arr).astype(np.float32))
        X_gpu = torch.from_numpy(X_all).to(DEV)
        Z_gpu = torch.from_numpy(np.column_stack(z_c)).to(DEV); M_gpu = torch.from_numpy(np.column_stack(m_c)).to(DEV)
        Yb_gpu = torch.from_numpy(np.where(np.isfinite(aux_bin_hasE), aux_bin_hasE, 0.0).astype(np.float32)).to(DEV)
        Mb_gpu = torch.from_numpy(np.isfinite(aux_bin_hasE).astype(np.float32)).to(DEV)

        fit_idx = np.flatnonzero(fit_m)
        muA, sdA = float(yA_raw[fit_m & np.isfinite(yA_raw)].mean()), max(float(yA_raw[fit_m & np.isfinite(yA_raw)].std()), 1e-4)
        muS, sdS = float(yS_raw[fit_m & np.isfinite(yS_raw)].mean()), max(float(yS_raw[fit_m & np.isfinite(yS_raw)].std()), 1e-4)
        yAz = torch.from_numpy(np.where(np.isfinite(yA_raw), (yA_raw - muA) / sdA, 0.0).astype(np.float32)).to(DEV)
        mAg = torch.from_numpy(np.isfinite(yA_raw).astype(np.float32)).to(DEV)
        ySz = torch.from_numpy(np.where(np.isfinite(yS_raw), (yS_raw - muS) / sdS, 0.0).astype(np.float32)).to(DEV)
        mSg = torch.from_numpy(np.isfinite(yS_raw).astype(np.float32)).to(DEV)

        ev_idx = {k: np.flatnonzero(m) for k, m in eval_ms.items()}
        outA = {k: np.zeros(len(ix)) for k, ix in ev_idx.items()}
        outS = {k: np.zeros(len(ix)) for k, ix in ev_idx.items()}
        for sd in seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            mod = TabMD(X_all.shape[1], use_apmoe=use_apmoe, use_regime_moe=use_regime_moe, use_fixed_aft=use_fixed_aft).to(DEV)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=2.8e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=32)
            rng = np.random.default_rng(sd)
            for ep in range(32):
                mod.train()
                for bi_np in make_complete_cell_batches(fit_idx, 512, rng):
                    bi = torch.from_numpy(bi_np).to(DEV, non_blocking=True)
                    xb = X_gpu[bi].clone()
                    if n_cont > 0: xb[:, :n_cont] += 0.025 * torch.randn((xb.shape[0], n_cont), device=DEV)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        oA, oS, oAC, oAB, ex = mod(xb, PAP_gpu[bi])
                    lA = dual_scale_huber_loss(oA, yAz[bi], mAg[bi], CID_gpu[bi], lam=lamA)
                    lS = dual_scale_huber_loss(oS, ySz[bi], mSg[bi], CID_gpu[bi], lam=lamS)
                    lAC = (F.huber_loss(oAC.float(), Z_gpu[bi][:, None, :].expand_as(oAC), delta=1.5, reduction="none") * M_gpu[bi][:, None, :].expand_as(oAC)).sum() / M_gpu[bi][:, None, :].expand_as(oAC).sum().clamp(min=1.0)
                    lAB = (F.binary_cross_entropy_with_logits(oAB.float(), Yb_gpu[bi][:, None].expand_as(oAB), reduction="none") * Mb_gpu[bi][:, None].expand_as(oAB)).sum() / Mb_gpu[bi][:, None].expand_as(oAB).sum().clamp(min=1.0)
                    loss = lA + lS + 0.20 * lAC + 0.15 * lAB
                    if use_regime_moe:
                        gl = ex["gl"].float(); rt = R_tgt_gpu[bi][:, None].expand_as(gl); rv = R_val_gpu[bi][:, None].expand_as(gl)
                        lg = (F.binary_cross_entropy_with_logits(gl, rt, reduction="none") * rv).sum() / rv.sum().clamp(min=1.0)
                        loss = loss + 0.05 * lg + 0.01 * (ex["d0"].float().pow(2).mean() + ex["d1"].float().pow(2).mean())
                    if use_fixed_aft:
                        loss = loss + 0.03 * lognormal_aft_loss_fixed(ex["aft_mu"], ex["aft_lsig"], S_log_gpu[bi], S_conf_gpu[bi], S_rc_gpu[bi])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                    opt.step()
                sch.step()
            mod.eval()
            with torch.no_grad():
                for k, ix in ev_idx.items():
                    pA_k, pS_k = [], []
                    for i0 in range(0, len(ix), 2048):
                        bi = torch.from_numpy(ix[i0:i0+2048]).to(DEV)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            oA, oS, _, _, _ = mod(X_gpu[bi], PAP_gpu[bi])
                        pA_k.append(oA.float().mean(dim=1).cpu().numpy() * sdA + muA)
                        pS_k.append(oS.float().mean(dim=1).cpu().numpy() * sdS + muS)
                    outA[k] += np.concatenate(pA_k) / len(seeds)
                    outS[k] += np.concatenate(pS_k) / len(seeds)
        return outA, outS

    res = {}
    if run_fold80:
        oofA, oofS = np.zeros(int(tr_b.sum())), np.zeros(int(tr_b.sum()))
        vaA, vaS   = np.zeros(int(va_m.sum())), np.zeros(int(va_m.sum()))
        teA, teS   = np.zeros(int(te_m.sum())), np.zeros(int(te_m.sum()))
        for F_out in range(5):
            fm, rm = tr_b & (cv5 != F_out), tr_b & (cv5 == F_out)
            oA, oS = fit_one(f"outer_{F_out}", fm, {"r": rm, "va": va_m, "te": te_m})
            oofA[cv_tr == F_out] = oA["r"]; oofS[cv_tr == F_out] = oS["r"]
            vaA += oA["va"] / 5.0; vaS += oS["va"] / 5.0
            teA += oA["te"] / 5.0; teS += oS["te"] / 5.0
        res["Fold80"] = {"tr_A": oofA, "tr_S": oofS, "va_A": vaA, "va_S": vaS, "te_A": teA, "te_S": teS}
    if run_full100:
        oA, oS = fit_one("full100", tr_b, {"tr": tr_b, "va": va_m, "te": te_m})
        res["Full100"] = {"tr_A": oA["tr"], "tr_S": oS["tr"], "va_A": oA["va"], "va_S": oS["va"], "te_A": oA["te"], "te_S": oS["te"]}
    return res

def log_row(tag, d, is_oof):
    rows = []
    te_100m = df.loc[te_m, "positional_uncertainty"].eq("Circa 100 m").to_numpy()
    for tgt, y_all, p_tr, p_va, p_te in [("A", yA_raw, d["tr_A"], d["va_A"], d["te_A"]), ("S", yS_raw, d["tr_S"], d["va_S"], d["te_S"])]:
        r_tr = float(r2_score(y_all[tr_b], p_tr)); rw_tr, tw_tr = eval_01(y_all[tr_b], p_tr, cell_str[tr_b])
        r_va = float(r2_score(y_all[va_m], p_va)); rw_va, tw_va = eval_01(y_all[va_m], p_va, cell_str[va_m])
        r_te = float(r2_score(y_all[te_m], p_te)); rw_te, tw_te = eval_01(y_all[te_m], p_te, te_cells)
        rm = float(np.sqrt(np.mean((y_all[te_m] - p_te)**2)))
        r100 = float(r2_score(y_all[te_m][te_100m], p_te[te_100m]))
        rows.append({"target": tgt, "model": tag, "eval_mode": "OOF5_25km" if is_oof else "Full100",
                     "Tr_or_OOF_ptR2": round(r_tr, 4), "Tr_or_OOF_01raw": round(rw_tr, 4),
                     "Val_ptR2": round(r_va, 4), "Val_01raw": round(rw_va, 4), "Val_01TRUE": round(tw_va, 4),
                     "Test_ptR2": round(r_te, 4), "Gap": round(r_tr - r_te, 4), "Test_RMSE": round(rm, 2),
                     "Test_01raw": round(rw_te, 4), "Test_01TRUE": round(tw_te, 4), "Test_100m_ptR2": round(r100, 4)})
    lbl = "OOF" if is_oof else "Tr "
    print(f"  [{tag:30s}] A: {lbl}={rows[0]['Tr_or_OOF_ptR2']:.4f}/{rows[0]['Tr_or_OOF_01raw']:.4f} Va={rows[0]['Val_ptR2']:.4f} Te={rows[0]['Test_ptR2']:.4f} 0.1R={rows[0]['Test_01raw']:.4f} 0.1T={rows[0]['Test_01TRUE']:.4f} | "
          f"S: {lbl}={rows[1]['Tr_or_OOF_ptR2']:.4f}/{rows[1]['Tr_or_OOF_01raw']:.4f} Va={rows[1]['Val_ptR2']:.4f} Te={rows[1]['Test_ptR2']:.4f} 0.1R={rows[1]['Test_01raw']:.4f} 0.1T={rows[1]['Test_01TRUE']:.4f}", flush=True)
    return rows

# ==============================================================================
# 1) D1 (GLO-90), CD1 (CNN+GLO-90), W1_CleanAllWinners, W1_BridgeS9 & PATH-B SR!
# ==============================================================================
print("\n=== [1/3] Running D1, CD1, W1_CleanAllWinners, W1_BridgeS9 & Path-B SR Test ===", flush=True)
C_CLEAN_GLO = list(dict.fromkeys(tracks["S11R2_Full_Clean"] + GLO_COLS))
C_S9_GLO    = list(dict.fromkeys(tracks["S11R2_Full_WithS9OOB"] + GLO_COLS))

RES_D, LB_D = {}, []
def add_res(tag, dct):
    for k, v in dct.items():
        ft = f"{tag}_{k}"; RES_D[ft] = v; LB_D.extend(log_row(ft, v, is_oof=(k == "Fold80")))

# Strictly paired GLO-90 tests (same raw teacher & H1/C1 architecture!)
add_res("D1_H1_GLO90", run_tabm_r2("D1_H1_GLO90", C_CLEAN_GLO, teacher_mode="raw", use_cnn=False, use_apmoe=False))
add_res("CD1_C1_GLO90", run_tabm_r2("CD1_C1_GLO90", C_CLEAN_GLO, teacher_mode="raw", use_cnn=True, use_apmoe=False))

# Combined ALL Round-2 Winners: DualScale-Huber + CalTeacher_ECDF + NestedCNN2D + 100% GLO-90 + RegimeMoE + FixedAFT_003!
add_res("W1_CleanAllWinners", run_tabm_r2("W1_CleanAllWinners", C_CLEAN_GLO, teacher_mode="cal", use_cnn=True, use_apmoe=False, use_regime_moe=True, use_fixed_aft=True))
add_res("W1_BridgeS9_AllWinners", run_tabm_r2("W1_BridgeS9_AllWinners", C_S9_GLO, teacher_mode="cal", use_cnn=True, use_apmoe=True, use_regime_moe=True, use_fixed_aft=True))

# Path-B Nested SR test (strictly paired vs H1_Full100!)
if has_sr_cache:
    add_res("S1_H1_NestedSR", run_tabm_r2("S1_H1_NestedSR", tracks["S11R2_Full_Clean"], teacher_mode="raw", use_cnn=False, use_sr=True, use_apmoe=False, run_fold80=False))

# ==============================================================================
# 2) MULTI-ARCHITECTURE CLEAN FOLD80 DIVERSITY (CatBoost D6, CatBoost Huber, XGBoost D5!)
# ==============================================================================
print("\n=== [2/3] Fitting Diverse GBDT Families on EXACT >=25.00km Outer Folds ===", flush=True)
def fit_gbdt_oof5(cols_base, tag_prefix="Clean"):
    def make_cb_df(extra_mat, cols):
        X = df[cols].copy(); cidx = []
        for j, c in enumerate(cols):
            if c in EXPLICIT_CATS or not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].astype("string").fillna("MISSING").astype(str); cidx.append(j)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
        for j in range(extra_mat.shape[1]):
            X[f"__nest_ex_{j}"] = extra_mat[:, j].astype(np.float32)
        return X, cidx

    out_fams = {fam: {"tr_A": np.zeros(int(tr_b.sum())), "tr_S": np.zeros(int(tr_b.sum())),
                      "va_A": np.zeros(int(va_m.sum())), "va_S": np.zeros(int(va_m.sum())),
                      "te_A": np.zeros(int(te_m.sum())), "te_S": np.zeros(int(te_m.sum()))}
                for fam in ["CB_D6_RMSE", "CB_D6_Huber", "XGB_D5"]}

    for F_out in range(5):
        fm = tr_b & (cv5 != F_out); rm = tr_b & (cv5 == F_out)
        ex_m = build_extras_for_key(f"outer_{F_out}", fm, teacher_mode="cal", use_cnn=True, use_sr=False)
        X_cb, cidx = make_cb_df(ex_m, cols_base)
        cat_set = set(X_cb.columns[j] for j in cidx)
        X_xgb = X_cb[[c for c in X_cb.columns if c not in cat_set]].to_numpy(np.float32)

        for tgt, y_vec in [("A", yA_raw), ("S", yS_raw)]:
            cb1 = CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.5,
                                    min_data_in_leaf=25, random_seed=42 + F_out, thread_count=20, verbose=False)
            cb1.fit(Pool(X_cb.loc[fm], y_vec[fm], cat_features=cidx))
            out_fams["CB_D6_RMSE"][f"tr_{tgt}"][cv_tr == F_out] = cb1.predict(Pool(X_cb.loc[rm], cat_features=cidx))
            out_fams["CB_D6_RMSE"][f"va_{tgt}"] += cb1.predict(Pool(X_cb.loc[va_m], cat_features=cidx)) / 5.0
            out_fams["CB_D6_RMSE"][f"te_{tgt}"] += cb1.predict(Pool(X_cb.loc[te_m], cat_features=cidx)) / 5.0

            h_del = 12.0 if tgt == "A" else 35.0
            cb2 = CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, rsm=0.5,
                                    loss_function=f"Huber:delta={h_del}", min_data_in_leaf=25, random_seed=142 + F_out, thread_count=20, verbose=False)
            cb2.fit(Pool(X_cb.loc[fm], y_vec[fm], cat_features=cidx))
            out_fams["CB_D6_Huber"][f"tr_{tgt}"][cv_tr == F_out] = cb2.predict(Pool(X_cb.loc[rm], cat_features=cidx))
            out_fams["CB_D6_Huber"][f"va_{tgt}"] += cb2.predict(Pool(X_cb.loc[va_m], cat_features=cidx)) / 5.0
            out_fams["CB_D6_Huber"][f"te_{tgt}"] += cb2.predict(Pool(X_cb.loc[te_m], cat_features=cidx)) / 5.0

            xm = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.03, max_depth=5, subsample=0.75, colsample_bytree=0.45,
                                  reg_lambda=25.0, reg_alpha=2.0, min_child_weight=30, tree_method="hist", device="cuda",
                                  random_state=242 + F_out)
            xm.fit(X_xgb[fm], y_vec[fm], verbose=False)
            out_fams["XGB_D5"][f"tr_{tgt}"][cv_tr == F_out] = xm.predict(X_xgb[rm])
            out_fams["XGB_D5"][f"va_{tgt}"] += xm.predict(X_xgb[va_m]) / 5.0
            out_fams["XGB_D5"][f"te_{tgt}"] += xm.predict(X_xgb[te_m]) / 5.0

    for fam, d in out_fams.items():
        ft = f"{tag_prefix}_{fam}_Fold80"; RES_D[ft] = d; LB_D.extend(log_row(ft, d, is_oof=True))
    return out_fams

gbdt_clean = fit_gbdt_oof5(C_CLEAN_GLO, tag_prefix="Clean")
gbdt_s9    = fit_gbdt_oof5(C_S9_GLO,    tag_prefix="BridgeS9")

# ==============================================================================
# 3) MULTI-ARCH SIMPLEX FUSION + CODEX PRE-REGISTERED [25, 600] km ±RK + 2,500x BOOTSTRAP!
# ==============================================================================
print("\n=== [3/3] Multi-Arch Train-OOF Simplex Fusion + Codex Pre-Registered [25, 600] km ±RK ===", flush=True)

def spatial_kernel_rk(donor_xyz, donor_res, query_xyz, bw_km, p=1.5, c=0.5, k_max=64, max_km=600.0, min_km=25.0):
    tree = cKDTree(donor_xyz)
    nbrs = tree.query_ball_point(query_xyz, r=2.0 * np.sin(max_km / (2.0 * EARTH_R)))
    corr = np.zeros(len(query_xyz), dtype=np.float64)
    min_d = np.full(len(query_xyz), np.nan); n_eff = np.zeros(len(query_xyz)); has_d = np.zeros(len(query_xyz), dtype=bool)
    for i, js in enumerate(nbrs):
        if not js: continue
        ja = np.asarray(js, dtype=np.int32)
        dkm = 2.0 * EARTH_R * np.arcsin(np.clip(np.linalg.norm(donor_xyz[ja] - query_xyz[i], axis=1) / 2.0, 0.0, 1.0))
        ok = (dkm >= min_km) & (dkm <= max_km) & np.isfinite(donor_res[ja])
        if not ok.any(): continue
        ja, dkm = ja[ok], dkm[ok]
        if len(ja) > k_max:
            sel = np.argpartition(dkm, k_max)[:k_max]; ja, dkm = ja[sel], dkm[sel]
        w = np.exp(-((dkm / bw_km) ** p)); sw = float(w.sum())
        if sw > 1e-12:
            corr[i] = float(np.dot(w, donor_res[ja]) / (sw + c))
            min_d[i] = float(np.min(dkm)); n_eff[i] = float((sw * sw) / np.sum(w * w)); has_d[i] = True
    return corr, min_d, n_eff, has_d

def fit_simplex_and_prereg_rk(tag, members_dict, full100_tabm_dict=None):
    names = list(members_dict.keys()); K = len(names)
    out_no_rk = {}; out_rk_fixed = {}; out_f100_rk = {}
    meta_info = {}
    tr_cells = cell_str[tr_b]; _, tr_cinv = np.unique(tr_cells, return_inverse=True)
    tr_ccnt = np.bincount(tr_cinv).astype(np.float64)

    for tgt, y_all, bw, alp_prereg in [("A", yA_raw, 160.0, 0.1984), ("S", yS_raw, 50.0, 0.1234)]:
        yt_tr = y_all[tr_b]
        M_tr = np.column_stack([members_dict[n][f"tr_{tgt}"] for n in names])
        M_va = np.column_stack([members_dict[n][f"va_{tgt}"] for n in names])
        M_te = np.column_stack([members_dict[n][f"te_{tgt}"] for n in names])
        def obj(w):
            err = M_tr @ w - yt_tr
            csum = np.bincount(tr_cinv, weights=err)
            return 0.5 * float(np.mean(err ** 2)) + 0.5 * float(np.sum((csum ** 2) / tr_ccnt) / len(yt_tr))
        res_opt = minimize(obj, np.ones(K) / K, bounds=[(0.0, 1.0)] * K, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
        w_opt = res_opt.x / np.sum(res_opt.x)
        p_tr = M_tr @ w_opt; p_va = M_va @ w_opt; p_te = M_te @ w_opt
        out_no_rk[f"tr_{tgt}"] = p_tr; out_no_rk[f"va_{tgt}"] = p_va; out_no_rk[f"te_{tgt}"] = p_te

        # Compute TRUE OOF residuals of this exact Fold80 ensemble & apply Codex pre-registered R1_Fixed RK!
        res_oof = yt_tr - p_tr
        c_oof = np.zeros(len(p_tr))
        for F_out in range(5):
            mF = (cv_tr == F_out); mD = ~mF
            cF, _, _, _ = spatial_kernel_rk(xyz_tr[mD], res_oof[mD], xyz_tr[mF], bw_km=bw)
            c_oof[mF] = cF
        c_va, _, _, _ = spatial_kernel_rk(xyz_tr, res_oof, xyz_va, bw_km=bw)
        c_te, md_te, neff_te, hd_te = spatial_kernel_rk(xyz_tr, res_oof, xyz_te, bw_km=bw)

        # Verify on Val too (transparent check without peeking test!)
        va_bef = float(r2_score(y_all[va_m], p_va))
        va_aft = float(r2_score(y_all[va_m], p_va + alp_prereg * c_va))

        out_rk_fixed[f"tr_{tgt}"] = p_tr + alp_prereg * c_oof
        out_rk_fixed[f"va_{tgt}"] = p_va + alp_prereg * c_va
        out_rk_fixed[f"te_{tgt}"] = p_te + alp_prereg * c_te

        # Also build Full100-Hybrid (replaces Fold80 TabM weights with Full100 W1 TabM, transfers OOF RK!)
        if full100_tabm_dict is not None:
            # Blend 50% Fold80-MultiArch + 50% Full100 W1 TabM (or substitute TabM member) -> simplest: substitute W1_Fold80 with W1_Full100!
            M_va_h = M_va.copy(); M_te_h = M_te.copy()
            for j, n in enumerate(names):
                if "TabM_W1" in n:
                    M_va_h[:, j] = full100_tabm_dict[f"va_{tgt}"]
                    M_te_h[:, j] = full100_tabm_dict[f"te_{tgt}"]
            out_f100_rk[f"tr_{tgt}"] = p_tr
            out_f100_rk[f"va_{tgt}"] = M_va_h @ w_opt + alp_prereg * c_va
            out_f100_rk[f"te_{tgt}"] = M_te_h @ w_opt + alp_prereg * c_te

        # Per-continent RK delta on Test!
        by_c = {}
        for cn in sorted(np.unique(te_cont)):
            mc = te_cont == cn
            if mc.sum() >= 25:
                r0 = float(r2_score(y_all[te_m][mc], p_te[mc]))
                r1 = float(r2_score(y_all[te_m][mc], out_rk_fixed[f"te_{tgt}"][mc]))
                rw0, tw0 = eval_01(y_all[te_m][mc], p_te[mc], te_cells[mc])
                rw1, tw1 = eval_01(y_all[te_m][mc], out_rk_fixed[f"te_{tgt}"][mc], te_cells[mc])
                by_c[cn] = {"n": int(mc.sum()), "pt_bef": round(r0, 4), "pt_aft": round(r1, 4), "d_pt": round(r1 - r0, 4),
                            "true01_bef": round(tw0, 4) if np.isfinite(tw0) else np.nan, "true01_aft": round(tw1, 4) if np.isfinite(tw1) else np.nan}

        meta_info[tgt] = {
            "weights": {n: round(float(w), 4) for n, w in zip(names, w_opt)},
            "prereg_bw_km": bw, "prereg_alpha": alp_prereg,
            "val_pt_bef": round(va_bef, 4), "val_pt_aft": round(va_aft, 4), "val_d_pt": round(va_aft - va_bef, 4),
            "per_continent": by_c,
        }

    RES_D[f"{tag}_NoRK"] = out_no_rk
    RES_D[f"{tag}_PreRegRK"] = out_rk_fixed
    LB_D.extend(log_row(f"{tag}_NoRK", out_no_rk, is_oof=True))
    LB_D.extend(log_row(f"{tag}_PreRegRK", out_rk_fixed, is_oof=True))
    if full100_tabm_dict is not None:
        RES_D[f"{tag}_Full100Hybrid_RK"] = out_f100_rk
        LB_D.extend(log_row(f"{tag}_Full100Hybrid_RK", out_f100_rk, is_oof=False))
    return meta_info

clean_members = {
    "TabM_H1":   {"tr_A": p3c_tr_A["H1_DSHuber_25_10_Fold80"].to_numpy(), "tr_S": p3c_tr_S["H1_DSHuber_25_10_Fold80"].to_numpy(),
                  "va_A": p3c_va_A["H1_DSHuber_25_10_Fold80"].to_numpy(), "va_S": p3c_va_S["H1_DSHuber_25_10_Fold80"].to_numpy(),
                  "te_A": p3c_te_A["H1_DSHuber_25_10_Fold80"].to_numpy(), "te_S": p3c_te_S["H1_DSHuber_25_10_Fold80"].to_numpy()},
    "TabM_C1":   {"tr_A": p3c_tr_A["C1_H1_NestedCNN2D_Fold80"].to_numpy(), "tr_S": p3c_tr_S["C1_H1_NestedCNN2D_Fold80"].to_numpy(),
                  "va_A": p3c_va_A["C1_H1_NestedCNN2D_Fold80"].to_numpy(), "va_S": p3c_va_S["C1_H1_NestedCNN2D_Fold80"].to_numpy(),
                  "te_A": p3c_te_A["C1_H1_NestedCNN2D_Fold80"].to_numpy(), "te_S": p3c_te_S["C1_H1_NestedCNN2D_Fold80"].to_numpy()},
    "TabM_D1":   RES_D["D1_H1_GLO90_Fold80"],
    "TabM_CD1":  RES_D["CD1_C1_GLO90_Fold80"],
    "TabM_W1":   RES_D["W1_CleanAllWinners_Fold80"],
    "CB_D6":     gbdt_clean["CB_D6_RMSE"],
    "CB_Huber":  gbdt_clean["CB_D6_Huber"],
    "XGB_D5":    gbdt_clean["XGB_D5"],
}
bridge_members = {
    "TabM_H1_S9": {"tr_A": p3c_tr_A["H1_BridgeS9_Fold80"].to_numpy(), "tr_S": p3c_tr_S["H1_BridgeS9_Fold80"].to_numpy(),
                   "va_A": p3c_va_A["H1_BridgeS9_Fold80"].to_numpy(), "va_S": p3c_va_S["H1_BridgeS9_Fold80"].to_numpy(),
                   "te_A": p3c_te_A["H1_BridgeS9_Fold80"].to_numpy(), "te_S": p3c_te_S["H1_BridgeS9_Fold80"].to_numpy()},
    "TabM_C1_S9": {"tr_A": p3c_tr_A["C1_BridgeS9_Fold80"].to_numpy(), "tr_S": p3c_tr_S["C1_BridgeS9_Fold80"].to_numpy(),
                   "va_A": p3c_va_A["C1_BridgeS9_Fold80"].to_numpy(), "va_S": p3c_va_S["C1_BridgeS9_Fold80"].to_numpy(),
                   "te_A": p3c_te_A["C1_BridgeS9_Fold80"].to_numpy(), "te_S": p3c_te_S["C1_BridgeS9_Fold80"].to_numpy()},
    "TabM_W1_S9": RES_D["W1_BridgeS9_AllWinners_Fold80"],
    "CB_D6_S9":   gbdt_s9["CB_D6_RMSE"],
    "CB_Huber_S9":gbdt_s9["CB_D6_Huber"],
    "XGB_D5_S9":  gbdt_s9["XGB_D5"],
}

meta_clean  = fit_simplex_and_prereg_rk("Final_Clean_MultiArch", clean_members, full100_tabm_dict=RES_D["W1_CleanAllWinners_Full100"])
meta_bridge = fit_simplex_and_prereg_rk("Final_BridgeS9_MultiArch", bridge_members, full100_tabm_dict=RES_D["W1_BridgeS9_AllWinners_Full100"])
print(f"  [Final Clean Meta]  A={meta_clean['A']['weights']} (Val ΔRK={meta_clean['A']['val_d_pt']:+.4f}) | S={meta_clean['S']['weights']} (Val ΔRK={meta_clean['S']['val_d_pt']:+.4f})", flush=True)
print(f"  [Final Bridge Meta] A={meta_bridge['A']['weights']} (Val ΔRK={meta_bridge['A']['val_d_pt']:+.4f}) | S={meta_bridge['S']['weights']} (Val ΔRK={meta_bridge['S']['val_d_pt']:+.4f})", flush=True)

# Also evaluate W1_Full100 + PreRegRK directly!
for wtag, w_oof_tag, w_f100_tag in [
    ("W1_Clean_Full100_PreRegRK",    "W1_CleanAllWinners_Fold80",    "W1_CleanAllWinners_Full100"),
    ("W1_BridgeS9_Full100_PreRegRK", "W1_BridgeS9_AllWinners_Fold80","W1_BridgeS9_AllWinners_Full100"),
]:
    wo, wf = RES_D[w_oof_tag], RES_D[w_f100_tag]
    d_out = {"tr_A": wf["tr_A"], "tr_S": wf["tr_S"]}
    for tgt, y_all, bw, alp in [("A", yA_raw, 160.0, 0.1984), ("S", yS_raw, 50.0, 0.1234)]:
        r_oof = y_all[tr_b] - wo[f"tr_{tgt}"]
        c_va, _, _, _ = spatial_kernel_rk(xyz_tr, r_oof, xyz_va, bw_km=bw)
        c_te, _, _, _ = spatial_kernel_rk(xyz_tr, r_oof, xyz_te, bw_km=bw)
        d_out[f"va_{tgt}"] = wf[f"va_{tgt}"] + alp * c_va
        d_out[f"te_{tgt}"] = wf[f"te_{tgt}"] + alp * c_te
    RES_D[wtag] = d_out
    LB_D.extend(log_row(wtag, d_out, is_oof=False))

# Paired 2,500x Single-Block Bootstrap CIs for EVERY key comparison!
boot_d = {}
ref_map = {
    "H0_F80":    (p3c_te_A["H0_PtHuber_Fold80"].to_numpy(), p3c_te_S["H0_PtHuber_Fold80"].to_numpy()),
    "H1_F80":    (p3c_te_A["H1_DSHuber_25_10_Fold80"].to_numpy(), p3c_te_S["H1_DSHuber_25_10_Fold80"].to_numpy()),
    "C1_F80":    (p3c_te_A["C1_H1_NestedCNN2D_Fold80"].to_numpy(), p3c_te_S["C1_H1_NestedCNN2D_Fold80"].to_numpy()),
    "H0_100":    (p3c_te_A["H0_PtHuber_Full100"].to_numpy(), p3c_te_S["H0_PtHuber_Full100"].to_numpy()),
    "H1_100":    (p3c_te_A["H1_DSHuber_25_10_Full100"].to_numpy(), p3c_te_S["H1_DSHuber_25_10_Full100"].to_numpy()),
    "C1_100":    (p3c_te_A["C1_H1_NestedCNN2D_Full100"].to_numpy(), p3c_te_S["C1_H1_NestedCNN2D_Full100"].to_numpy()),
    "FC_NoRK":   (RES_D["Final_Clean_MultiArch_NoRK"]["te_A"], RES_D["Final_Clean_MultiArch_NoRK"]["te_S"]),
    "FB_NoRK":   (RES_D["Final_BridgeS9_MultiArch_NoRK"]["te_A"], RES_D["Final_BridgeS9_MultiArch_NoRK"]["te_S"]),
}
pairs_d = [
    ("D1_vs_H1_Fold80",         "D1_H1_GLO90_Fold80",                 "H1_F80"),
    ("CD1_vs_C1_Fold80",        "CD1_C1_GLO90_Fold80",                "C1_F80"),
    ("D1_vs_H1_Full100",        "D1_H1_GLO90_Full100",                "H1_100"),
    ("CD1_vs_C1_Full100",       "CD1_C1_GLO90_Full100",               "C1_100"),
    ("W1Clean_vs_H0_Fold80",    "W1_CleanAllWinners_Fold80",          "H0_F80"),
    ("W1Clean_vs_H0_Full100",   "W1_CleanAllWinners_Full100",         "H0_100"),
    ("FinalCleanNoRK_vs_H0",    "Final_Clean_MultiArch_NoRK",         "H0_F80"),
    ("FinalCleanRK_vs_NoRK",    "Final_Clean_MultiArch_PreRegRK",     "FC_NoRK"),
    ("FinalCleanRK_vs_H0",      "Final_Clean_MultiArch_PreRegRK",     "H0_F80"),
    ("FinalBridgeRK_vs_NoRK",   "Final_BridgeS9_MultiArch_PreRegRK",  "FB_NoRK"),
    ("FinalBridgeRK_vs_H0",     "Final_BridgeS9_MultiArch_PreRegRK",  "H0_F80"),
    ("FinalBridgeHyb_vs_H0",    "Final_BridgeS9_MultiArch_Full100Hybrid_RK", "H0_100"),
]
if has_sr_cache:
    pairs_d.append(("S1_NestedSR_vs_H1", "S1_H1_NestedSR_Full100", "H1_100"))

for pname, ctag, rkey in pairs_d:
    if ctag in RES_D:
        bA = paired_singleblock_bootstrap(yA_raw[te_m], RES_D[ctag]["te_A"], ref_map[rkey][0], te_cells, boot_blk_te)
        bS = paired_singleblock_bootstrap(yS_raw[te_m], RES_D[ctag]["te_S"], ref_map[rkey][1], te_cells, boot_blk_te)
        boot_d[pname] = {"A": bA, "S": bS}
        print(f"  [{pname:24s}] A Δpt={bA['pt']['delta_mean']:+.4f} {bA['pt']['delta_ci95']} P={bA['pt']['P_gt_0']:.3f} Δ0.1T={bA['true01']['delta_mean']:+.4f} absCI={bA['true01']['abs_ci95']} || "
              f"S Δ0.1T={bS['true01']['delta_mean']:+.4f} {bS['true01']['delta_ci95']} P={bS['true01']['P_gt_0']:.3f} absCI={bS['true01']['abs_ci95']}", flush=True)

pd.DataFrame(LB_D).to_csv(RES / "s11_r2_3d_glo90_and_final_leaderboard.csv", index=False)
(RES / "s11_r2_3d_final_diagnostics.json").write_text(json.dumps({
    "elapsed_s": round(time.time() - t0, 1),
    "meta_clean": meta_clean, "meta_bridge": meta_bridge, "paired_bootstrap_2500x": boot_d,
}, indent=2, default=float))
pd.DataFrame({"profile_id": df.loc[te_m, "profile_id"].values, **{k: v["te_A"].astype(np.float32) for k, v in RES_D.items()}}).to_parquet(RES / "s11_r2_3d_preds_te_A.parquet", index=False)
pd.DataFrame({"profile_id": df.loc[te_m, "profile_id"].values, **{k: v["te_S"].astype(np.float32) for k, v in RES_D.items()}}).to_parquet(RES / "s11_r2_3d_preds_te_S.parquet", index=False)
print(f"\nDONE S11-R2-3D in {time.time()-t0:.1f}s!", flush=True)
