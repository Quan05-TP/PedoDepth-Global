"""
Global Stage 10 — Step 5 (RTX 5090 GPU, ~6 min):
TRUE 0.1° 2D HIGH-RESOLUTION RS/DEM VISION-TABULAR CNN + DUAL-(A & S) MULTI-TASK DEEP SUITE!
============================================================================================
1) Phase A — Strict 5-Fold Spatial-Block (>=25km) Pure-2D Vision CNN (PatchOnlyCNN_2D_OOB):
   - Takes ONLY the 10 x 30 x 30 pixel-aligned 2D 0.1° Bare-Earth DEM + WorldCover image patch
     + exact point catena coordinates (rx, ry) via F.grid_sample + cos(lat), |lat|/90.
   - 8-fold Dihedral D4 augmentation (flip/rotate 2D patch AND transform (rx,ry) identically!) + 4x TTA!
   - Produces ZERO-LEAKAGE OOB 2D visual factors (oob_cnn2d_A, oob_cnn2d_S, oob_cnn2d_e0..e5) for ALL 72,921 profiles!
2) Phase B — Multimodal Vision-Tabular PatchResNet2D_DualAS (2 seeds + 4x TTA):
   - Fuses 2D 10x30x30 DEM+WorldCover ResNet + exact point F.grid_sample catena readout + Earth-System tabular encoder
   - Simultaneously predicts BOTH A_cm AND S_solum_cm (+ 4 aux S-structure heads) with separate best checkpoints per target!
   - Trained on BOTH Bench26k (T4) AND Expanded58k (T5_Expanded73k_Aligned, 0.45x extra weight, src=0 at inference!).
3) Phase C — Joint Multi-Task TabM_MTL_DualAS & ResNet_MTL_DualAS (2 seeds each):
   - Simultaneously predicts A_cm AND S_solum_cm (+ 4 aux S heads) ingesting T4/T5 + oob_cnn2d factors!
   - Includes 100% coordinate-free TabM_MTL_DualAS_NoCoords_Exp58k for sparse continents (Africa/Asia/SA/EU)!
Saves:
  - stage10_oob_cnn2d_factors.parquet (72,921 x 9)
  - results/preds_deep_A.parquet & results/preds_deep_S.parquet (all benchmark 41,630 train/val/test rows!)
"""
from pathlib import Path
import copy
import json
import random
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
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

ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage10"
RES = OUT / "results"
RES.mkdir(parents=True, exist_ok=True)

print(f"[Step 5] RTX 5090 Dual-(A & S) 2D Patch-CNN + TabM-MTL Suite on {DEV}...", flush=True)
df = pd.read_parquet(OUT / "stage10_master_73k.parquet")
df["profile_id"] = df["profile_id"].astype(str)
fg = json.loads((OUT / "stage10_feature_groups.json").read_text())
EXPLICIT_CATS = set(fg["explicit_cats"])
N = len(df)

# Load compact (NC, 10, 30, 30) float16 2D DEM+WorldCover patches and map every profile -> cell patch index
npz = np.load(OUT / "stage10_all_01deg_patches_10x30x30.npz", allow_pickle=True)
PATCH_TENSOR = np.nan_to_num(npz["patches"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)  # (NC, 10, 30, 30)
c_keys = npz["cell_keys"]
ck_to_i = {str(k): i for i, k in enumerate(c_keys)}
lat10 = np.floor(df["latitude"].to_numpy(np.float64) * 10.0).astype(int)
lon10 = np.floor(df["longitude"].to_numpy(np.float64) * 10.0).astype(int)
pt_cid = np.array([ck_to_i.get(f"{a}_{b}", 0) for a, b in zip(lat10, lon10)], dtype=np.int32)
print(f"  Loaded 2D Patch Tensor: {PATCH_TENSOR.shape} (~{PATCH_TENSOR.nbytes/1e6:.0f} MB) mapped to {N:,} profiles", flush=True)

# Point catena coords (rx, ry in [0,1]) inside 0.1-deg cell
rx_all = np.clip(df["pt01_rx"].fillna(0.5).to_numpy(np.float32), 0.01, 0.99)
ry_all = np.clip(df["pt01_ry"].fillna(0.5).to_numpy(np.float32), 0.01, 0.99)
lat_rad = np.radians(df["latitude"].to_numpy(np.float64))
geo3_all = np.column_stack([
    np.cos(lat_rad),
    np.abs(df["latitude"].to_numpy(np.float64)) / 90.0,
    np.sin(lat_rad),
]).astype(np.float32)

# Masks & targets
tr_b = df["split"].eq("train").to_numpy()
tr_ew = df["split"].eq("train_extra_wosis").to_numpy()
tr_ks = df["split"].eq("train_extra_kssl").to_numpy()
tr_exp = tr_b | tr_ew | tr_ks
va_m = df["split"].eq("val").to_numpy()
te_m = df["split"].eq("test").to_numpy()
bench_m = tr_b | va_m | te_m

yA_raw  = df["A_cm"].to_numpy(np.float64)
yA_harm = df["A_cm_harm"].to_numpy(np.float64)
yS_raw  = df["S_solum_cm"].to_numpy(np.float64)
yS_harm = df["S_solum_cm_harm"].to_numpy(np.float64)

# Auxiliary S-structure targets (strictly training loss only!)
aux_raw = [
    df["S_B_thk_cm"].to_numpy(np.float64),
    df["S_E_thk_cm"].to_numpy(np.float64),
    df["S_has_E"].to_numpy(np.float64),
    df["S_CR_top_cm"].to_numpy(np.float64),
]

# Precompute 0.1° TRUE wR2 evaluator for BOTH A_cm and S_solum_cm on benchmark test (9,377)!
te_df = df.loc[te_m, ["cell01", "A_cm", "S_solum_cm"]].reset_index(drop=True)
def eval_01_true(y_true, y_pred, cells):
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    sub = pd.DataFrame({"cell": cells[ok], "y": y_true[ok], "p": y_pred[ok]})
    ag = sub.groupby("cell").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    yc, pc, nc = ag["y"].to_numpy(float), ag["p"].to_numpy(float), ag["n"].to_numpy(float)
    ss_w = float(np.sum((sub["y"] - sub.groupby("cell")["y"].transform("mean")) ** 2))
    df_w = max(1, len(sub) - len(ag))
    sw2 = ss_w / df_w
    yb = float(np.average(yc, weights=nc))
    wv = float(np.average((yc - yb) ** 2, weights=nc))
    wm = float(np.average((pc - yc) ** 2, weights=nc))
    wn = float(np.average(sw2 / nc, weights=nc))
    raw_w = float(1.0 - wm / max(1e-6, wv))
    true_w = float(1.0 - max(0.0, wm - wn) / max(1e-6, wv - wn))
    return raw_w, true_w

def log_dual_metrics(name, pA_bench, pS_bench):
    # pA_bench, pS_bench are aligned to ALL N rows (evaluate strictly on bench tr_b / va_m / te_m!)
    res = {}
    for tgt, y_t, p_t in [("A", yA_raw, pA_bench), ("S", yS_raw, pS_bench)]:
        m_tr = tr_b & np.isfinite(y_t)
        m_va = va_m & np.isfinite(y_t)
        m_te = te_m & np.isfinite(y_t)
        r_tr = float(r2_score(y_t[m_tr], p_t[m_tr]))
        r_va = float(r2_score(y_t[m_va], p_t[m_va]))
        r_te = float(r2_score(y_t[m_te], p_t[m_te]))
        rw, tw = eval_01_true(y_t[m_te], p_t[m_te], df.loc[m_te, "cell01"].astype(str).to_numpy())
        res[tgt] = (r_tr, r_va, r_te, r_tr - r_te, rw, tw)
    print(f"  [{name:32s}] A: Tr={res['A'][0]:.4f} Va={res['A'][1]:.4f} Te={res['A'][2]:.4f} Gap={res['A'][3]:+.3f} 0.1T={res['A'][5]:.4f} | "
          f"S: Tr={res['S'][0]:.4f} Va={res['S'][1]:.4f} Te={res['S'][2]:.4f} Gap={res['S'][3]:+.3f} 0.1T={res['S'][5]:.4f}", flush=True)
    return res

# Exact D4 dihedral augmentation on (B, C, H, W) + exact matching point coord transform (rx, ry in [0, 1])!
def apply_d4(x_img, rx, ry, k_rot, do_flip):
    # x_img: (B, C, H, W); rx in [0,1] (col/W), ry in [0,1] (row/H)
    if do_flip:
        x_img = torch.flip(x_img, dims=[3])  # horizontal flip
        rx = 1.0 - rx
    if k_rot == 1:  # 90 deg CCW: (r, c) -> (W-1-c, r)
        x_img = torch.rot90(x_img, 1, dims=[2, 3])
        rx, ry = ry, 1.0 - rx
    elif k_rot == 2:  # 180 deg
        x_img = torch.rot90(x_img, 2, dims=[2, 3])
        rx, ry = 1.0 - rx, 1.0 - ry
    elif k_rot == 3:  # 270 deg CCW
        x_img = torch.rot90(x_img, 3, dims=[2, 3])
        rx, ry = 1.0 - ry, rx
    return x_img, rx, ry

def grid_sample_point(fmap, rx, ry):
    # fmap: (B, C, H, W); rx, ry: (B,) in [0, 1] -> grid in [-1, 1] with (x, y) order
    gx = (rx * 2.0 - 1.0).view(-1, 1, 1, 1)
    gy = (ry * 2.0 - 1.0).view(-1, 1, 1, 1)
    grid = torch.cat([gx, gy], dim=-1)  # (B, 1, 1, 2)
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
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))

class PatchBackbone2D(nn.Module):
    """Learns BOTH cell-level 0.1° geomorphic/land-cover pattern AND exact point catena location via F.grid_sample!"""
    def __init__(self, c_in=10, emb_dim=32, drop=0.20):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c_in, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.SiLU())
        self.b1 = ConvResBlock2D(24, 32, stride=1, drop=drop)  # 30x30
        self.b2 = ConvResBlock2D(32, 48, stride=2, drop=drop)  # 15x15
        self.b3 = ConvResBlock2D(48, 64, stride=2, drop=drop)  # 8x8
        # 32 (pt F1) + 48 (pt F2) + 64 (cell avg F3) + 64 (cell max F3) = 208
        self.proj = nn.Sequential(
            nn.Linear(208, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(96, emb_dim), nn.LayerNorm(emb_dim), nn.SiLU(),
        )

    def forward(self, img, rx, ry):
        f1 = self.b1(self.stem(img))
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        pt1 = grid_sample_point(f1, rx, ry)
        pt2 = grid_sample_point(f2, rx, ry)
        g_avg = f3.mean(dim=(2, 3))
        g_max = f3.amax(dim=(2, 3))
        return self.proj(torch.cat([pt1, pt2, g_avg, g_max], dim=1))

# ==============================================================================
# PHASE A: Strict 5-Fold Spatial-Block (>=25km) Pure-2D Vision CNN (PatchOnlyCNN_2D_OOB)
# ==============================================================================
print("\n=== [Phase A] 5-Fold Spatial-Block Pure 2D 0.1° DEM+WorldCover Vision CNN (OOB Factor Extractor) ===", flush=True)

# Assign extra training rows to nearest benchmark train spatial cv_fold (strictly >=25km from val/test already!)
cv_fold = df["cv_fold"].fillna(-1).to_numpy(int)
tr_b_idx = np.flatnonzero(tr_b)
xyz_all = np.column_stack([
    np.cos(lat_rad) * np.cos(np.radians(df["longitude"].to_numpy(float))),
    np.cos(lat_rad) * np.sin(np.radians(df["longitude"].to_numpy(float))),
    np.sin(lat_rad),
])
_, nn_tr = cKDTree(xyz_all[tr_b_idx]).query(xyz_all[tr_ew | tr_ks], k=1)
cv_fold_all = cv_fold.copy()
cv_fold_all[tr_ew | tr_ks] = cv_fold[tr_b_idx[nn_tr]]

class PatchOnlyCNN2D(nn.Module):
    def __init__(self, emb_dim=6):
        super().__init__()
        self.vis = PatchBackbone2D(c_in=10, emb_dim=32, drop=0.22)
        self.bot = nn.Sequential(nn.Linear(32 + 3, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, emb_dim))
        self.head = nn.Linear(emb_dim, 2)  # [A_std, S_std]

    def forward(self, img, rx, ry, geo3):
        v = self.vis(img, rx, ry)
        e = self.bot(torch.cat([v, geo3], dim=1))
        return self.head(F.silu(e)), e

# Standardize A & S strictly on benchmark train
muA, sdA = float(np.nanmean(yA_raw[tr_b])), float(np.nanstd(yA_raw[tr_b]))
muS, sdS = float(np.nanmean(yS_raw[tr_b])), float(np.nanstd(yS_raw[tr_b]))

oob_cnn2d_A = np.zeros(N, dtype=np.float32)
oob_cnn2d_S = np.zeros(N, dtype=np.float32)
oob_cnn2d_E = np.zeros((N, 6), dtype=np.float32)
val_test_A_acc = np.zeros(N, dtype=np.float32)
val_test_S_acc = np.zeros(N, dtype=np.float32)
val_test_E_acc = np.zeros((N, 6), dtype=np.float32)

PATCH_T_CPU = torch.from_numpy(PATCH_TENSOR)  # stay in pinned/CPU RAM, fast index to GPU!
RX_CPU = torch.from_numpy(rx_all)
RY_CPU = torch.from_numpy(ry_all)
G3_CPU = torch.from_numpy(geo3_all)

def predict_patch_only_tta(model, idx_arr, bs=1024):
    model.eval()
    n_s = len(idx_arr)
    out_p = np.zeros((n_s, 2), dtype=np.float32)
    out_e = np.zeros((n_s, 6), dtype=np.float32)
    tta_cfgs = [(0, False), (1, False), (2, False), (0, True)]
    with torch.no_grad():
        for i0 in range(0, n_s, bs):
            sl = idx_arr[i0:i0+bs]
            cids = pt_cid[sl]
            img = PATCH_T_CPU[cids].to(DEV, non_blocking=True)
            rx  = RX_CPU[sl].to(DEV, non_blocking=True)
            ry  = RY_CPU[sl].to(DEV, non_blocking=True)
            g3  = G3_CPU[sl].to(DEV, non_blocking=True)
            p_acc = 0.0; e_acc = 0.0
            for kr, fl in tta_cfgs:
                im_a, rx_a, ry_a = apply_d4(img, rx, ry, kr, fl)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p, e = model(im_a, rx_a, ry_a, g3)
                p_acc = p_acc + p.float()
                e_acc = e_acc + e.float()
            out_p[i0:i0+bs] = (p_acc / len(tta_cfgs)).cpu().numpy()
            out_e[i0:i0+bs] = (e_acc / len(tta_cfgs)).cpu().numpy()
    return out_p, out_e

vt_idx = np.flatnonzero(va_m | te_m)
for f in range(5):
    torch.manual_seed(100 + f); np.random.seed(100 + f)
    f_tr = np.flatnonzero(tr_exp & (cv_fold_all != f))
    f_va = np.flatnonzero(tr_exp & (cv_fold_all == f))
    f_va_bench = np.flatnonzero(tr_b & (cv_fold == f))
    # Sample weights: 1.0 bench train, 0.45 extra harmonized train!
    w_tr = np.where(tr_b[f_tr], 1.0, 0.45).astype(np.float32)
    yA_tr_z = np.where(np.isfinite(yA_harm[f_tr]), (yA_harm[f_tr] - muA) / sdA, 0.0).astype(np.float32)
    mA_tr   = np.isfinite(yA_harm[f_tr]).astype(np.float32)
    yS_tr_z = np.where(np.isfinite(yS_harm[f_tr]), (yS_harm[f_tr] - muS) / sdS, 0.0).astype(np.float32)
    mS_tr   = np.isfinite(yS_harm[f_tr]).astype(np.float32)

    mod = PatchOnlyCNN2D(emb_dim=6).to(DEV)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
    n_ep = 18
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    best_sc, best_st = -1e9, None
    bs = 512

    for ep in range(n_ep):
        mod.train()
        perm = np.random.permutation(len(f_tr))
        for i0 in range(0, len(f_tr), bs):
            bi = perm[i0:i0+bs]
            sl = f_tr[bi]
            img = PATCH_T_CPU[pt_cid[sl]].to(DEV, non_blocking=True)
            rx  = RX_CPU[sl].to(DEV, non_blocking=True)
            ry  = RY_CPU[sl].to(DEV, non_blocking=True)
            g3  = G3_CPU[sl].to(DEV, non_blocking=True)
            kr  = random.randint(0, 3); fl = random.random() < 0.5
            img, rx, ry = apply_d4(img, rx, ry, kr, fl)

            yA_b = torch.from_numpy(yA_tr_z[bi]).to(DEV)
            mA_b = torch.from_numpy(mA_tr[bi]).to(DEV)
            yS_b = torch.from_numpy(yS_tr_z[bi]).to(DEV)
            mS_b = torch.from_numpy(mS_tr[bi]).to(DEV)
            w_b  = torch.from_numpy(w_tr[bi]).to(DEV)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = mod(img, rx, ry, g3)
                lA = (F.huber_loss(pred[:, 0], yA_b, delta=1.5, reduction="none") * mA_b * w_b).sum() / (mA_b * w_b).sum().clamp(min=1.0)
                lS = (F.huber_loss(pred[:, 1], yS_b, delta=1.5, reduction="none") * mS_b * w_b).sum() / (mS_b * w_b).sum().clamp(min=1.0)
                loss = lA + lS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step()
        sch.step()
        if ep >= 4 and (ep % 2 == 1 or ep == n_ep - 1):
            pv, _ = predict_patch_only_tta(mod, f_va_bench, bs=1024)
            rA = r2_score(yA_raw[f_va_bench], pv[:, 0] * sdA + muA)
            okS = np.isfinite(yS_raw[f_va_bench])
            rS = r2_score(yS_raw[f_va_bench][okS], pv[okS, 1] * sdS + muS)
            if 0.5 * (rA + rS) > best_sc:
                best_sc = 0.5 * (rA + rS)
                best_st = copy.deepcopy(mod.state_dict())

    mod.load_state_dict(best_st)
    pv_all, ev_all = predict_patch_only_tta(mod, f_va)
    oob_cnn2d_A[f_va] = pv_all[:, 0] * sdA + muA
    oob_cnn2d_S[f_va] = pv_all[:, 1] * sdS + muS
    oob_cnn2d_E[f_va] = ev_all
    pvt, evt = predict_patch_only_tta(mod, vt_idx)
    val_test_A_acc[vt_idx] += (pvt[:, 0] * sdA + muA) / 5.0
    val_test_S_acc[vt_idx] += (pvt[:, 1] * sdS + muS) / 5.0
    val_test_E_acc[vt_idx] += evt / 5.0
    print(f"  Fold {f}/5 PatchOnlyCNN2D best mean R2={best_sc:.4f} ({time.time()-t0:.1f}s)", flush=True)

oob_cnn2d_A[vt_idx] = val_test_A_acc[vt_idx]
oob_cnn2d_S[vt_idx] = val_test_S_acc[vt_idx]
oob_cnn2d_E[vt_idx] = val_test_E_acc[vt_idx]

log_dual_metrics("Pure2D_PatchOnly_CNN_01deg", oob_cnn2d_A, oob_cnn2d_S)

oob_df = pd.DataFrame({"profile_id": df["profile_id"].values, "oob_cnn2d_A": oob_cnn2d_A, "oob_cnn2d_S": oob_cnn2d_S})
for j in range(6):
    oob_df[f"oob_cnn2d_e{j}"] = oob_cnn2d_E[:, j]
oob_df.to_parquet(OUT / "stage10_oob_cnn2d_factors.parquet", index=False)
# Attach OOB 2D visual factors into df for Phase C TabM/ResNet!
for c in [c for c in oob_df.columns if c != "profile_id"]:
    df[c] = oob_df[c].to_numpy(np.float32)
OOB_CNN_COLS = [c for c in oob_df.columns if c != "profile_id"]
print(f"  Saved stage10_oob_cnn2d_factors.parquet (+8 OOB 2D visual cols!) ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# TABULAR PREPROCESSING HELPER (FIT STRICTLY ON TRAINING MASK -> ZERO LEAKAGE!)
# ==============================================================================
def build_dl_matrix(cols, fit_mask, zero_extra_flags=False):
    num_c = [c for c in cols if c not in EXPLICIT_CATS and pd.api.types.is_numeric_dtype(df[c])]
    cat_c = [c for c in cols if c not in num_c]
    mat_list = []
    for c in num_c:
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)
        miss = (~np.isfinite(v)).astype(np.float32)
        if not np.isfinite(v[fit_mask]).any():
            continue
        med = float(np.nanmedian(v[fit_mask]))
        v_f = np.where(np.isfinite(v), v, med)
        lo, hi = np.quantile(v_f[fit_mask], [0.001, 0.999])
        v_f = np.clip(v_f, lo, hi)
        mat_list.append(v_f.astype(np.float32))
        mr = float(miss[fit_mask].mean())
        if 0.01 < mr < 0.95 and not c.startswith("src_is_extra"):
            mat_list.append(miss)
    X_num = np.column_stack(mat_list)
    scaler = RobustScaler()
    scaler.fit(X_num[fit_mask])
    X_num_s = np.clip(scaler.transform(X_num), -8.0, 8.0).astype(np.float32)

    ohe_list = []
    for c in cat_c:
        s = df[c].astype("string").fillna("unknown").astype(str)
        vc = s.iloc[fit_mask].value_counts()
        top_cats = vc[vc >= 40].index[:12].tolist()
        for cat_v in top_cats:
            ohe_list.append((s == cat_v).to_numpy(np.float32)[:, None])
    X_all = np.hstack([X_num_s] + ohe_list).astype(np.float32) if ohe_list else X_num_s
    return X_all

def prep_aux(fit_mask):
    z_list, m_list = [], []
    for arr in aux_raw:
        ok = fit_mask & np.isfinite(arr)
        mu, sd = float(arr[ok].mean()), max(float(arr[ok].std()), 1e-4)
        z_list.append(np.where(np.isfinite(arr), (arr - mu) / sd, 0.0).astype(np.float32))
        m_list.append(np.isfinite(arr).astype(np.float32))
    return np.column_stack(z_list), np.column_stack(m_list)

# Containers for benchmark (41,630) predictions of BOTH A_cm and S_solum_cm!
preds_A = {"profile_id": df.loc[bench_m, "profile_id"].values, "split": df.loc[bench_m, "split"].values,
           "Deep_Pure2D_PatchOnly_CNN": oob_cnn2d_A[bench_m]}
preds_S = {"profile_id": df.loc[bench_m, "profile_id"].values, "split": df.loc[bench_m, "split"].values,
           "Deep_Pure2D_PatchOnly_CNN": oob_cnn2d_S[bench_m]}

# ==============================================================================
# PHASE B: Multimodal Vision-Tabular PatchResNet2D_DualAS (Bench26k & Exp58k, 2 seeds + 4x TTA!)
# ==============================================================================
print("\n=== [Phase B] Multimodal 2D-Image + Tabular PatchResNet2D_DualAS (Bench26k & Exp58k) ===", flush=True)

class PatchResNet2DDualAS(nn.Module):
    def __init__(self, d_tab, drop=0.38):
        super().__init__()
        self.vis = PatchBackbone2D(c_in=10, emb_dim=48, drop=0.20)
        self.tab_in = nn.Sequential(nn.Linear(d_tab, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(drop))
        self.tab_b1 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(drop), nn.Linear(256, 256), nn.LayerNorm(256))
        self.fuse   = nn.Sequential(nn.Linear(256 + 48, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(drop))
        self.head_A = nn.Linear(192, 1)
        self.head_S = nn.Linear(192, 1)
        self.head_aux = nn.Linear(192, 4)

    def forward(self, img, rx, ry, x_tab):
        v = self.vis(img, rx, ry)
        h = self.tab_in(x_tab)
        h = F.silu(h + self.tab_b1(h))
        z = self.fuse(torch.cat([h, v], dim=1))
        return self.head_A(z).squeeze(-1), self.head_S(z).squeeze(-1), self.head_aux(z)

def train_patch_resnet_dual(name, feat_cols, use_expanded=False, seeds=(42, 137)):
    fit_mask = tr_exp if use_expanded else tr_b
    X_tab = build_dl_matrix(feat_cols, fit_mask)
    Z_aux, M_aux = prep_aux(fit_mask)
    yA_use = yA_harm if use_expanded else yA_raw
    yS_use = yS_harm if use_expanded else yS_raw
    mu_a, sd_a = float(np.nanmean(yA_raw[tr_b])), float(np.nanstd(yA_raw[tr_b]))
    mu_s, sd_s = float(np.nanmean(yS_raw[tr_b])), float(np.nanstd(yS_raw[tr_b]))

    tr_idx = np.flatnonzero(fit_mask)
    va_idx = np.flatnonzero(va_m)
    be_idx = np.flatnonzero(bench_m)
    w_tr = np.where(tr_b[tr_idx], 1.0, 0.45).astype(np.float32)

    X_CPU = torch.from_numpy(X_tab)
    pA_ens = np.zeros(N, dtype=np.float64)
    pS_ens = np.zeros(N, dtype=np.float64)

    def pred_tta(model, idx_arr, bs=1024):
        model.eval()
        pA = np.zeros(len(idx_arr), dtype=np.float32)
        pS = np.zeros(len(idx_arr), dtype=np.float32)
        tta_cfgs = [(0, False), (1, False), (2, False), (0, True)]
        with torch.no_grad():
            for i0 in range(0, len(idx_arr), bs):
                sl = idx_arr[i0:i0+bs]
                img = PATCH_T_CPU[pt_cid[sl]].to(DEV, non_blocking=True)
                rx  = RX_CPU[sl].to(DEV, non_blocking=True)
                ry  = RY_CPU[sl].to(DEV, non_blocking=True)
                xt  = X_CPU[sl].to(DEV, non_blocking=True)
                a_acc, s_acc = 0.0, 0.0
                for kr, fl in tta_cfgs:
                    im_a, rx_a, ry_a = apply_d4(img, rx, ry, kr, fl)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        oa, os_, _ = model(im_a, rx_a, ry_a, xt)
                    a_acc = a_acc + oa.float()
                    s_acc = s_acc + os_.float()
                pA[i0:i0+bs] = (a_acc / len(tta_cfgs)).cpu().numpy() * sd_a + mu_a
                pS[i0:i0+bs] = (s_acc / len(tta_cfgs)).cpu().numpy() * sd_s + mu_s
        return pA, pS

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        mod = PatchResNet2DDualAS(X_tab.shape[1], drop=0.38).to(DEV)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.2e-3, weight_decay=3.0e-2)
        n_ep = 28 if use_expanded else 34
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
        bestA, stA = -1e9, None
        bestS, stS = -1e9, None
        bs = 512

        yA_z = np.where(np.isfinite(yA_use[tr_idx]), (yA_use[tr_idx] - mu_a) / sd_a, 0.0).astype(np.float32)
        mA_t = np.isfinite(yA_use[tr_idx]).astype(np.float32)
        yS_z = np.where(np.isfinite(yS_use[tr_idx]), (yS_use[tr_idx] - mu_s) / sd_s, 0.0).astype(np.float32)
        mS_t = np.isfinite(yS_use[tr_idx]).astype(np.float32)
        ok_va_S = np.isfinite(yS_raw[va_idx])

        for ep in range(n_ep):
            mod.train()
            perm = np.random.permutation(len(tr_idx))
            for i0 in range(0, len(tr_idx), bs):
                bi = perm[i0:i0+bs]
                sl = tr_idx[bi]
                img = PATCH_T_CPU[pt_cid[sl]].to(DEV, non_blocking=True)
                rx  = RX_CPU[sl].to(DEV, non_blocking=True)
                ry  = RY_CPU[sl].to(DEV, non_blocking=True)
                xt  = X_CPU[sl].to(DEV, non_blocking=True)
                kr  = random.randint(0, 3); fl = random.random() < 0.5
                img, rx, ry = apply_d4(img, rx, ry, kr, fl)
                # Mild Gaussian input jitter on tabular to curb overfitting
                xt = xt + 0.04 * torch.randn_like(xt)

                ya_b = torch.from_numpy(yA_z[bi]).to(DEV); ma_b = torch.from_numpy(mA_t[bi]).to(DEV)
                ys_b = torch.from_numpy(yS_z[bi]).to(DEV); ms_b = torch.from_numpy(mS_t[bi]).to(DEV)
                za_b = torch.from_numpy(Z_aux[sl]).to(DEV); zma_b = torch.from_numpy(M_aux[sl]).to(DEV)
                w_b  = torch.from_numpy(w_tr[bi]).to(DEV)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oa, os_, oaux = mod(img, rx, ry, xt)
                    lA = (F.huber_loss(oa, ya_b, delta=1.6, reduction="none") * ma_b * w_b).sum() / (ma_b * w_b).sum().clamp(min=1.0)
                    lS = (F.huber_loss(os_, ys_b, delta=1.6, reduction="none") * ms_b * w_b).sum() / (ms_b * w_b).sum().clamp(min=1.0)
                    l_aux = (F.huber_loss(oaux, za_b, delta=1.5, reduction="none") * zma_b).sum() / zma_b.sum().clamp(min=1.0)
                    loss = lA + lS + 0.25 * l_aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sch.step()
            if ep >= 4:
                vaA, vaS = pred_tta(mod, va_idx, bs=1024)
                rA = float(r2_score(yA_raw[va_idx], vaA))
                rS = float(r2_score(yS_raw[va_idx][ok_va_S], vaS[ok_va_S]))
                if rA > bestA:
                    bestA, stA = rA, copy.deepcopy(mod.state_dict())
                if rS > bestS:
                    bestS, stS = rS, copy.deepcopy(mod.state_dict())

        # Separate best spatial-val checkpoints for A and S!
        mod.load_state_dict(stA)
        pA_b, _ = pred_tta(mod, be_idx)
        pA_ens[be_idx] += pA_b / len(seeds)

        mod.load_state_dict(stS)
        _, pS_b = pred_tta(mod, be_idx)
        pS_ens[be_idx] += pS_b / len(seeds)

    log_dual_metrics(name, pA_ens, pS_ens)
    preds_A[name] = pA_ens[bench_m].astype(np.float32)
    preds_S[name] = pS_ens[bench_m].astype(np.float32)

train_patch_resnet_dual("Deep_PatchResNet2D_DualAS_Bench", fg["T4_MegaAll_PlusS9OOB"], use_expanded=False, seeds=(42, 137))
train_patch_resnet_dual("Deep_PatchResNet2D_DualAS_Exp58k", fg["T5_Expanded73k_Aligned"], use_expanded=True, seeds=(42, 137))

# ==============================================================================
# PHASE C: Joint Multi-Task TabM_MTL_DualAS & ResNet_MTL_DualAS (ingesting OOB 2D CNN factors!)
# ==============================================================================
print("\n=== [Phase C] Joint Multi-Task TabM-MTL-DualAS & ResNet-MTL-DualAS (+ OOB 2D CNN Factors) ===", flush=True)

class TabMDualAS(nn.Module):
    def __init__(self, d_in, k=24, d_block=384, n_blocks=3, dropout=0.38):
        super().__init__()
        self.backbone = TabM.make(n_num_features=d_in, d_out=d_block, k=k, n_blocks=n_blocks, d_block=d_block, dropout=dropout)
        self.head_A   = nn.Linear(d_block, 1)
        self.head_S   = nn.Linear(d_block, 1)
        self.head_aux = nn.Linear(d_block, 4)

    def forward(self, x):
        h = F.silu(self.backbone(x))  # (B, k, d_block)
        return self.head_A(h).squeeze(-1), self.head_S(h).squeeze(-1), self.head_aux(h)  # (B, k), (B, k), (B, k, 4)

class ResNetDualAS(nn.Module):
    def __init__(self, d_in, d=320, n_blocks=3, dropout=0.40):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d), nn.LayerNorm(d))
            for _ in range(n_blocks)
        ])
        self.head_A = nn.Linear(d, 1)
        self.head_S = nn.Linear(d, 1)
        self.head_aux = nn.Linear(d, 4)

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = F.silu(h + blk(h))
        return self.head_A(h).squeeze(-1).unsqueeze(1), self.head_S(h).squeeze(-1).unsqueeze(1), self.head_aux(h).unsqueeze(1)

def train_tab_mtl_dual(name, arch, feat_cols, use_expanded=False, seeds=(42, 137)):
    fit_mask = tr_exp if use_expanded else tr_b
    cols_u = list(dict.fromkeys(feat_cols + OOB_CNN_COLS))
    X_all = build_dl_matrix(cols_u, fit_mask)
    Z_aux, M_aux = prep_aux(fit_mask)
    yA_use = yA_harm if use_expanded else yA_raw
    yS_use = yS_harm if use_expanded else yS_raw
    mu_a, sd_a = float(np.nanmean(yA_raw[tr_b])), float(np.nanstd(yA_raw[tr_b]))
    mu_s, sd_s = float(np.nanmean(yS_raw[tr_b])), float(np.nanstd(yS_raw[tr_b]))

    tr_idx = np.flatnonzero(fit_mask)
    va_idx = np.flatnonzero(va_m)
    be_idx = np.flatnonzero(bench_m)
    w_tr = np.where(tr_b[tr_idx], 1.0, 0.45).astype(np.float32)

    X_gpu = torch.from_numpy(X_all).to(DEV)
    pA_ens = np.zeros(N, dtype=np.float64)
    pS_ens = np.zeros(N, dtype=np.float64)

    def pred_batch(model, idx_arr, bs=2048):
        model.eval()
        pA = np.zeros(len(idx_arr), dtype=np.float32)
        pS = np.zeros(len(idx_arr), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, len(idx_arr), bs):
                sl = idx_arr[i0:i0+bs]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oa, os_, _ = model(X_gpu[sl])
                pA[i0:i0+bs] = oa.float().mean(dim=1).cpu().numpy() * sd_a + mu_a
                pS[i0:i0+bs] = os_.float().mean(dim=1).cpu().numpy() * sd_s + mu_s
        return pA, pS

    yA_z = np.where(np.isfinite(yA_use[tr_idx]), (yA_use[tr_idx] - mu_a) / sd_a, 0.0).astype(np.float32)
    mA_t = np.isfinite(yA_use[tr_idx]).astype(np.float32)
    yS_z = np.where(np.isfinite(yS_use[tr_idx]), (yS_use[tr_idx] - mu_s) / sd_s, 0.0).astype(np.float32)
    mS_t = np.isfinite(yS_use[tr_idx]).astype(np.float32)
    ok_va_S = np.isfinite(yS_raw[va_idx])

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        if arch == "tabm":
            mod = TabMDualAS(X_all.shape[1], k=24, d_block=384, n_blocks=3, dropout=0.38).to(DEV)
            lr, wd, n_ep = 1.6e-3, 2.5e-2, (32 if use_expanded else 38)
        else:
            mod = ResNetDualAS(X_all.shape[1], d=320, n_blocks=3, dropout=0.40).to(DEV)
            lr, wd, n_ep = 1.2e-3, 3.0e-2, (32 if use_expanded else 38)

        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
        bestA, stA = -1e9, None
        bestS, stS = -1e9, None
        bs = 512

        for ep in range(n_ep):
            mod.train()
            perm = np.random.permutation(len(tr_idx))
            for i0 in range(0, len(tr_idx), bs):
                bi = perm[i0:i0+bs]
                sl = tr_idx[bi]
                xb = X_gpu[sl] + 0.04 * torch.randn_like(X_gpu[sl])
                ya_b = torch.from_numpy(yA_z[bi]).to(DEV)[:, None]
                ma_b = torch.from_numpy(mA_t[bi]).to(DEV)[:, None]
                ys_b = torch.from_numpy(yS_z[bi]).to(DEV)[:, None]
                ms_b = torch.from_numpy(mS_t[bi]).to(DEV)[:, None]
                za_b = torch.from_numpy(Z_aux[sl]).to(DEV)[:, None, :]
                zma_b = torch.from_numpy(M_aux[sl]).to(DEV)[:, None, :]
                w_b  = torch.from_numpy(w_tr[bi]).to(DEV)[:, None]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oa, os_, oaux = mod(xb)
                    lA = (F.huber_loss(oa, ya_b.expand_as(oa), delta=1.6, reduction="none") * ma_b * w_b).sum() / (ma_b * w_b * oa.shape[1]).sum().clamp(min=1.0)
                    lS = (F.huber_loss(os_, ys_b.expand_as(os_), delta=1.6, reduction="none") * ms_b * w_b).sum() / (ms_b * w_b * os_.shape[1]).sum().clamp(min=1.0)
                    l_aux = (F.huber_loss(oaux, za_b.expand_as(oaux), delta=1.5, reduction="none") * zma_b).sum() / (zma_b * oaux.shape[1]).sum().clamp(min=1.0)
                    loss = lA + lS + 0.25 * l_aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sch.step()
            if ep >= 4:
                vaA, vaS = pred_batch(mod, va_idx)
                rA = float(r2_score(yA_raw[va_idx], vaA))
                rS = float(r2_score(yS_raw[va_idx][ok_va_S], vaS[ok_va_S]))
                if rA > bestA:
                    bestA, stA = rA, copy.deepcopy(mod.state_dict())
                if rS > bestS:
                    bestS, stS = rS, copy.deepcopy(mod.state_dict())

        mod.load_state_dict(stA)
        pA_b, _ = pred_batch(mod, be_idx)
        pA_ens[be_idx] += pA_b / len(seeds)

        mod.load_state_dict(stS)
        _, pS_b = pred_batch(mod, be_idx)
        pS_ens[be_idx] += pS_b / len(seeds)

    log_dual_metrics(name, pA_ens, pS_ens)
    preds_A[name] = pA_ens[bench_m].astype(np.float32)
    preds_S[name] = pS_ens[bench_m].astype(np.float32)

train_tab_mtl_dual("Deep_TabM_MTL_DualAS_Bench",     "tabm",   fg["T4_MegaAll_PlusS9OOB"],   use_expanded=False, seeds=(42, 137))
train_tab_mtl_dual("Deep_TabM_MTL_DualAS_Exp58k",    "tabm",   fg["T5_Expanded73k_Aligned"], use_expanded=True,  seeds=(42, 137))
train_tab_mtl_dual("Deep_TabM_MTL_DualAS_NoCoords",  "tabm",   fg["T5_Expanded73k_NoCoords"],use_expanded=True,  seeds=(42, 137))
train_tab_mtl_dual("Deep_ResNet_MTL_DualAS_Bench",   "resnet", fg["T4_MegaAll_PlusS9OOB"],   use_expanded=False, seeds=(42, 137))
train_tab_mtl_dual("Deep_ResNet_MTL_DualAS_Exp58k",  "resnet", fg["T5_Expanded73k_Aligned"], use_expanded=True,  seeds=(42, 137))

pd.DataFrame(preds_A).to_parquet(RES / "preds_deep_A.parquet", index=False)
pd.DataFrame(preds_S).to_parquet(RES / "preds_deep_S.parquet", index=False)
print(f"\nDONE Step 5! Saved preds_deep_A.parquet & preds_deep_S.parquet ({len(preds_A)-2} models each!) in {time.time()-t0:.1f}s!", flush=True)
