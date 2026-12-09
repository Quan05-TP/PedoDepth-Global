"""
Global Stage 10 — Step 1 (~25s, 100% Local Disk):
Expands Global Real Measured A-Layer & S-Layer Training Profiles from 26,675 -> ~60,000+!
  1) Keeps the EXACT frozen global spatial-block benchmark (41,630: train=26,675, val=5,578, test=9,377).
  2) Extracts ALL brand-new non-duplicate real measured A + S profiles from WoSIS_2023_horizons_subset.zip
     using our verified 98.75%-exact contiguous-surface-A + solum-S parser:
       - Strictly >= 25.05 km from EVERY global val & test profile (asserted!)
       - Strictly >= 50 m from existing benchmark train profiles (zero duplicates!)
       - Merges existing CHELSA + HYDE + GLiM + Geomorpho + CRU + LUH2 from joined_legacy.parquet!
  3) Appends brand-new non-duplicate USDA-KSSL profiles (strictly >= 25.05 km from global val/test & >= 50 m from WoSIS).
  4) Samples local FAO HWSD v2.0 (1 km + 0.1-deg cell mean) for ALL ~70,000+ profiles in ~12s!
"""
from pathlib import Path
import io
import subprocess
import time
import zipfile
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
WOSIS = ROOT / "wosis_oa_benchmark_20261117"
S9 = ROOT / "na_a_gemini_20261126/global_stage9"
MEGA = ROOT / "na_a_gemini_20261126/mega_all_data"
OUT = ROOT / "na_a_gemini_20261126/global_stage10"
OUT.mkdir(parents=True, exist_ok=True)
EARTH_R = 6371.0088

print("[1/5] Loading frozen 41,630 global benchmark base...", flush=True)
bench = pd.read_parquet(S9 / "global_41630_base.parquet")
bench["profile_id"] = bench["profile_id"].astype(str)
bench["source"] = "wosis_bench"
N_B = len(bench)

ho_m = bench["split"].isin(["val", "test"]).to_numpy()
tr_m = bench["split"].eq("train").to_numpy()
xyz_ho = bench.loc[ho_m, ["coord_x", "coord_y", "coord_z"]].to_numpy(np.float64)
xyz_tr = bench.loc[tr_m, ["coord_x", "coord_y", "coord_z"]].to_numpy(np.float64)
tree_ho = cKDTree(xyz_ho)
tree_tr = cKDTree(xyz_tr)

def to_xyz(lat_a, lon_a):
    la, lo = np.radians(lat_a), np.radians(lon_a)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

def chord_to_km(ch):
    return 2.0 * EARTH_R * np.arcsin(np.clip(ch / 2.0, 0.0, 1.0))

print("\n[2/5] Parsing brand-new real measured A + S profiles from WoSIS_2023_horizons_subset.zip...", flush=True)
zpath = WOSIS / "raw/WoSIS_2023_horizons_subset.zip"
with zipfile.ZipFile(zpath) as zf:
    prof = pd.read_csv(
        zf.open("WoSIS_2023_December/wosis_202312_profiles.tsv"),
        sep="\t",
        usecols=["profile_id", "dataset_code", "country_name", "longitude", "latitude", "positional_uncertainty"],
        low_memory=False,
    )
    sites = pd.read_csv(
        zf.open("WoSIS_2023_December/wosis_202312_sites.tsv"),
        sep="\t",
        usecols=["country_name", "continent"],
        low_memory=False,
    ).dropna().drop_duplicates("country_name")
    lay = pd.read_csv(
        zf.open("WoSIS_2023_December/wosis_202312_layers.tsv"),
        sep="\t",
        usecols=["profile_id", "layer_name", "upper_depth", "lower_depth"],
        low_memory=False,
    )

prof["profile_id"] = prof["profile_id"].astype(str)
lay["profile_id"] = lay["profile_id"].astype(str)
exist_pids = set(bench["profile_id"].tolist())

# Filter candidate extra profiles by coordinates & >=25.05 km from holdout FIRST (fast!)
cand = prof[(~prof["profile_id"].isin(exist_pids)) & prof["latitude"].notna() & prof["longitude"].notna()].copy()
cand = cand[cand["latitude"].between(-60, 80) & cand["longitude"].between(-180, 180)].drop_duplicates("profile_id")
xyz_c = to_xyz(cand["latitude"].to_numpy(float), cand["longitude"].to_numpy(float))
km_ho = chord_to_km(tree_ho.query(xyz_c, k=1)[0])
km_tr = chord_to_km(tree_tr.query(xyz_c, k=1)[0])
cand = cand[(km_ho >= 25.05) & (km_tr >= 0.05)].copy()
print(f"  Spatial-safe non-duplicate WoSIS candidates (>=25.05km from holdout): {len(cand):,}", flush=True)

# Parse A_cm (exact 98.75% rule!), S_solum_cm, S_B_thk_cm, S_E_thk_cm, S_has_E, S_CR_top_cm, has_ap!
cand_pids = set(cand["profile_id"].tolist())
lay = lay[lay["profile_id"].isin(cand_pids)].copy()
lay["upper_depth"] = pd.to_numeric(lay["upper_depth"], errors="coerce")
lay["lower_depth"] = pd.to_numeric(lay["lower_depth"], errors="coerce")
lay = lay[lay["upper_depth"].notna() & lay["lower_depth"].notna() & (lay["lower_depth"] > lay["upper_depth"])].copy()
lay["ln_str"] = lay["layer_name"].fillna("").astype(str).str.strip()
lay["master"] = lay["ln_str"].str.lstrip("0123456789").str[:1].str.upper()

# Fast vectorized S-layer metrics
s_sol = lay[lay["master"].isin(["A", "E", "B"])].groupby("profile_id")["lower_depth"].max().clip(1.0, 250.0)
b_top = lay[lay["master"] == "B"].groupby("profile_id")["upper_depth"].min()
b_bot = lay[lay["master"] == "B"].groupby("profile_id")["lower_depth"].max()
s_b   = (b_bot - b_top).clip(0.0, 250.0)
s_e   = lay[lay["master"] == "E"].assign(thk=lambda x: (x["lower_depth"] - x["upper_depth"]).clip(lower=0)).groupby("profile_id")["thk"].sum().clip(0.0, 150.0)
s_cr  = lay[lay["master"].isin(["C", "R"])].groupby("profile_id")["upper_depth"].min().clip(1.0, 250.0)

# Contiguous surface A horizon parser (matches enhanced.parquet 98.75% within 0.5cm!)
lay_s = lay.sort_values(["profile_id", "upper_depth", "lower_depth"])
a_rows = {}
for pid, g in lay_s.groupby("profile_id", sort=False):
    names = g["ln_str"].tolist()
    u = g["upper_depth"].to_numpy(float)
    l = g["lower_depth"].to_numpy(float)
    a_u, a_l, has_p = None, None, 0
    started = False
    for nm, ui, li in zip(names, u, l):
        nu = nm.upper()
        if not started and (nu.startswith("O") or nu.startswith("L") or nu.startswith("F") or nu.startswith("H")):
            continue
        is_a = nu.startswith("A") and not (len(nu) >= 2 and nu[1] in ("B", "C", "E", "R"))
        if is_a:
            if not started:
                a_u, a_l = ui, li
                started = True
            else:
                a_l = max(a_l, li)
            if "P" in nu:
                has_p = 1
        else:
            if started:
                break
            elif nu.startswith("A"):
                a_u, a_l = ui, li
                started = True
                if "P" in nu:
                    has_p = 1
                break
            else:
                break
    if a_u is not None and a_l is not None and a_u <= 5.0 and 1.0 <= (a_l - a_u) <= 150.0:
        a_rows[pid] = (a_l - a_u, has_p)

cand["A_cm"] = cand["profile_id"].map(lambda p: a_rows[p][0] if p in a_rows else np.nan).astype(np.float32)
cand["has_ap"] = cand["profile_id"].map(lambda p: a_rows[p][1] if p in a_rows else 0).astype(np.int8)
cand["S_solum_cm"] = cand["profile_id"].map(s_sol).astype(np.float32)
cand["S_B_thk_cm"] = cand["profile_id"].map(s_b).fillna(0.0).astype(np.float32)
cand["S_E_thk_cm"] = cand["profile_id"].map(s_e).fillna(0.0).astype(np.float32)
cand["S_has_E"] = (cand["S_E_thk_cm"] > 0.5).astype(np.int8)
cand["S_has_B"] = (cand["S_B_thk_cm"] > 0.5).astype(np.int8)
cand["S_CR_top_cm"] = cand["profile_id"].map(s_cr).astype(np.float32)
cand["S_A_frac"] = (cand["A_cm"] / np.maximum(cand["S_solum_cm"].fillna(cand["A_cm"]), cand["A_cm"])).clip(0.01, 1.0).astype(np.float32)

# Keep extra WoSIS profiles that have valid A_cm OR valid S_solum_cm!
extra_w = cand[cand["A_cm"].notna() | cand["S_solum_cm"].between(2.0, 250.0)].copy()
c2cont = dict(zip(sites["country_name"], sites["continent"]))
extra_w["continent"] = extra_w["country_name"].map(c2cont).fillna("Other")
extra_w["split"] = "train_extra_wosis"
extra_w["source"] = "wosis_extra"
extra_w["cv_fold"] = -1
xyz_ew = to_xyz(extra_w["latitude"].to_numpy(float), extra_w["longitude"].to_numpy(float))
extra_w["coord_x"] = xyz_ew[:, 0].astype(np.float32)
extra_w["coord_y"] = xyz_ew[:, 1].astype(np.float32)
extra_w["coord_z"] = xyz_ew[:, 2].astype(np.float32)
extra_w["cell01"] = (np.floor(extra_w["latitude"] * 10.0).astype(int).astype(str) + "_" +
                     np.floor(extra_w["longitude"] * 10.0).astype(int).astype(str))

# Merge CHELSA + HYDE + GLiM + Geomorpho + CRU + LUH2 from joined_legacy.parquet for extra_w!
leg = pd.read_parquet(WOSIS / "results/data/joined_legacy.parquet")
leg["profile_id"] = leg["profile_id"].astype(str)
leg_cov_cols = [c for c in leg.columns if c in bench.columns and c not in extra_w.columns and c not in ("A_cm", "O_cm", "legacy_A_depth_cm", "split")]
extra_w = extra_w.merge(leg[["profile_id"] + leg_cov_cols].drop_duplicates("profile_id"), on="profile_id", how="left")
print(f"  Clean Extra WoSIS kept: {len(extra_w):,} (valid A={extra_w['A_cm'].notna().sum():,}, valid S={extra_w['S_solum_cm'].notna().sum():,})", flush=True)
print(f"    Extra WoSIS A_cm mean={extra_w['A_cm'].mean():.2f} sd={extra_w['A_cm'].std():.2f} | S_solum mean={extra_w['S_solum_cm'].mean():.2f} sd={extra_w['S_solum_cm'].std():.2f}", flush=True)
print("    Extra WoSIS by continent:\n", extra_w["continent"].value_counts().to_string(), flush=True)

print("\n[3/5] Appending deduplicated USDA-KSSL real measured A + S profiles (>=25.05km from holdout)...", flush=True)
kssl_all = pd.read_parquet(MEGA / "all_40200_profiles.parquet")
kssl_all["profile_id"] = kssl_all["profile_id"].astype(str)
kssl = kssl_all[kssl_all["source"] == "kssl_new"].copy()
xyz_k = to_xyz(kssl["latitude"].to_numpy(float), kssl["longitude"].to_numpy(float))
km_k_ho = chord_to_km(tree_ho.query(xyz_k, k=1)[0])
km_k_ew = chord_to_km(cKDTree(xyz_ew).query(xyz_k, k=1)[0])
kssl = kssl[(km_k_ho >= 25.05) & (km_k_ew >= 0.05)].copy()
kssl["split"] = "train_extra_kssl"
kssl["source"] = "kssl_new"
kssl["continent"] = "Northern America"
kssl["cv_fold"] = -1
kssl["cell01"] = (np.floor(kssl["latitude"] * 10.0).astype(int).astype(str) + "_" +
                  np.floor(kssl["longitude"] * 10.0).astype(int).astype(str))
if "S_A_frac" not in kssl.columns:
    kssl["S_A_frac"] = (kssl["A_cm"] / np.maximum(kssl["S_solum_cm"].fillna(kssl["A_cm"]), kssl["A_cm"])).clip(0.01, 1.0).astype(np.float32)
print(f"  Deduplicated KSSL kept: {len(kssl):,} (valid A={kssl['A_cm'].notna().sum():,}, valid S={kssl['S_solum_cm'].notna().sum():,})", flush=True)

# Concatenate into unified master profile table!
keep_cols = list(bench.columns)
for sub_df in (extra_w, kssl):
    for c in keep_cols:
        if c not in sub_df.columns:
            sub_df[c] = np.nan
unified = pd.concat([bench[keep_cols], extra_w[keep_cols], kssl[keep_cols]], ignore_index=True)
unified["profile_id"] = unified["profile_id"].astype(str)
assert unified["profile_id"].nunique() == len(unified), "Duplicate profile_id!"

# FINAL IRONCLAD LEAKAGE ASSERTION across ALL training sources vs ALL val/test!
all_extra = unified["split"].isin(["train_extra_wosis", "train_extra_kssl"]).to_numpy()
xyz_all_ex = unified.loc[all_extra, ["coord_x", "coord_y", "coord_z"]].to_numpy(np.float64)
min_km_final = chord_to_km(tree_ho.query(xyz_all_ex, k=1)[0]).min()
print(f"\n[4/5] FINAL ZERO-LEAKAGE AUDIT: {all_extra.sum():,} extra train profiles -> ANY global val/test min_dist = {min_km_final:.2f} km!", flush=True)
assert min_km_final >= 25.00, f"LEAKAGE DETECTED: {min_km_final}"
print(f"  Unified table shape={unified.shape} | splits={unified['split'].value_counts().to_dict()}", flush=True)
print(f"  Total unique 0.1-deg cells: {unified['cell01'].nunique():,} (benchmark cells={bench['cell01'].nunique():,})", flush=True)
unified.to_parquet(OUT / "stage10_unified_profiles.parquet", index=False)

print("\n[5/5] Sampling local FAO HWSD v2.0 (1km + 0.1-deg cell mean) for ALL unified profiles...", flush=True)
t_hw = time.time()
MDB = MEGA / "hwsd2_db/HWSD2.mdb"
BIL = MEGA / "hwsd2_raster/HWSD2.bil"
lats = unified["latitude"].to_numpy(np.float64)
lons = unified["longitude"].to_numpy(np.float64)
NU = len(unified)

with rasterio.open(BIL) as src:
    arr = src.read(1)
    H, W = arr.shape
    rr, cc = rasterio.transform.rowcol(src.transform, lons, lats)
    rows = np.clip(np.asarray(rr, dtype=np.int64), 0, H - 1)
    cols = np.clip(np.asarray(cc, dtype=np.int64), 0, W - 1)
    smu_id = arr[rows, cols].astype(np.int64)
    bad = np.flatnonzero((smu_id == 65535) | (smu_id <= 0))
    for i in bad:
        r, c = rows[i], cols[i]
        patch = arr[max(0, r-1):min(H, r+2), max(0, c-1):min(W, c+2)]
        ok = patch[(patch > 0) & (patch < 65535)]
        if len(ok) > 0:
            vals, cnts = np.unique(ok, return_counts=True)
            smu_id[i] = int(vals[np.argmax(cnts)])
        else:
            smu_id[i] = -1
    cell_r0 = (rows // 12) * 12
    cell_c0 = (cols // 12) * 12
    uniq_cells = {}
    for i in range(NU):
        k = (int(cell_r0[i]), int(cell_c0[i]))
        if k not in uniq_cells:
            blk = arr[k[0]:min(H, k[0]+12), k[1]:min(W, k[1]+12)].ravel()
            uniq_cells[k] = blk[(blk > 0) & (blk < 65535)]
del arr

all_smus = set(np.unique(smu_id[smu_id > 0]).tolist())
for ok in uniq_cells.values():
    if len(ok) > 0:
        all_smus.update(np.unique(ok).tolist())

def read_mdb(tbl):
    proc = subprocess.run(["mdb-export", str(MDB), tbl], capture_output=True, text=True, check=True)
    return pd.read_csv(io.StringIO(proc.stdout), low_memory=False)

smu = read_mdb("HWSD2_SMU")
smu["HWSD2_SMU_ID"] = pd.to_numeric(smu["HWSD2_SMU_ID"], errors="coerce")
smu = smu[smu["HWSD2_SMU_ID"].isin(all_smus)].copy()
smu["HWSD2_SMU_ID"] = smu["HWSD2_SMU_ID"].astype(np.int64)
smu["SHARE"] = pd.to_numeric(smu["SHARE"], errors="coerce").fillna(0.0)
dom_smu = smu.sort_values(["HWSD2_SMU_ID", "SHARE"], ascending=[True, False]).drop_duplicates("HWSD2_SMU_ID").set_index("HWSD2_SMU_ID")

lay_h = read_mdb("HWSD2_LAYERS")
lay_h["HWSD2_SMU_ID"] = pd.to_numeric(lay_h["HWSD2_SMU_ID"], errors="coerce")
lay_h = lay_h[lay_h["HWSD2_SMU_ID"].isin(all_smus)].copy()
lay_h["HWSD2_SMU_ID"] = lay_h["HWSD2_SMU_ID"].astype(np.int64)
lay_h["SHARE"] = pd.to_numeric(lay_h["SHARE"], errors="coerce").fillna(0.0)
lay_h["LAYER"] = lay_h["LAYER"].astype(str).str.strip().str.upper()

feat = pd.DataFrame(index=sorted(all_smus))
feat.index.name = "HWSD2_SMU_ID"
for c in ["WRB4", "WRB2", "FAO90", "KOPPEN", "DRAINAGE"]:
    if c in dom_smu.columns:
        feat[f"hwsd2_dom_{c.lower()}"] = dom_smu[c].fillna("missing").astype(str)
for c in ["ROOT_DEPTH", "AWC", "ROOTS", "IL", "BULK_DENSITY", "SHARE"]:
    if c in dom_smu.columns:
        v = pd.to_numeric(dom_smu[c], errors="coerce"); v[v < 0] = np.nan
        feat[f"hwsd2_dom_{c.lower()}"] = v.astype(np.float32)
for c in ["ROOT_DEPTH", "AWC", "ROOTS", "IL"]:
    if c in smu.columns:
        v = pd.to_numeric(smu[c], errors="coerce"); v[v < 0] = np.nan
        g = pd.DataFrame({"id": smu["HWSD2_SMU_ID"], "wv": v * smu["SHARE"], "wk": np.where(v.notna(), smu["SHARE"], 0.0)}).groupby("id").sum()
        feat[f"hwsd2_cw_{c.lower()}"] = (g["wv"] / np.maximum(g["wk"], 1e-6)).where(g["wk"] > 0).astype(np.float32)
feat["hwsd2_n_comp"] = smu.groupby("HWSD2_SMU_ID").size().astype(np.float32)

# Include D1..D7 (0-200cm!) so S-layer (Solum ~110cm) sees deep D5(80-100), D6(100-150), D7(150-200) transitions!!
for c in ["ORG_CARBON", "CLAY", "SAND", "COARSE", "BULK", "PH_WATER", "TOTAL_N", "CN_RATIO", "CEC_SOIL", "BSAT", "TCARBON_EQ"]:
    if c in lay_h.columns:
        lay_h[c] = pd.to_numeric(lay_h[c], errors="coerce")
        lay_h.loc[lay_h[c] < 0, c] = np.nan

for dcode in ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]:
    sub = lay_h[lay_h["LAYER"] == dcode]
    props = (["ORG_CARBON", "CLAY", "SAND", "COARSE", "BULK", "PH_WATER", "TOTAL_N", "CN_RATIO", "CEC_SOIL", "BSAT", "TCARBON_EQ"]
             if dcode in ("D1", "D2") else ["ORG_CARBON", "CLAY", "SAND", "COARSE", "BULK", "PH_WATER"])
    for p in props:
        if p in sub.columns:
            wv = sub[p] * sub["SHARE"]
            wk = np.where(sub[p].notna(), sub["SHARE"], 0.0)
            g = pd.DataFrame({"id": sub["HWSD2_SMU_ID"].values, "wv": wv.values, "wk": wk}).groupby("id").sum()
            feat[f"hwsd2_{dcode.lower()}_{p.lower()}"] = (g["wv"] / np.maximum(g["wk"], 1e-6)).where(g["wk"] > 0).astype(np.float32)

# Both A-horizon (D1->D2/D3) AND S-horizon (D1/D3 -> D5/D6/D7) vertical profile jumps!!
oc1, oc2, oc3, oc4 = [feat[f"hwsd2_d{k}_org_carbon"].to_numpy(float) for k in (1, 2, 3, 4)]
feat["hwsd2_oc_ratio_d2_d1"]  = ((oc2 + 0.05) / (oc1 + 0.05)).astype(np.float32)
feat["hwsd2_oc_ratio_d3_d1"]  = ((oc3 + 0.05) / (oc1 + 0.05)).astype(np.float32)
feat["hwsd2_oc_ratio_d4_d1"]  = ((oc4 + 0.05) / (oc1 + 0.05)).astype(np.float32)
feat["hwsd2_clay_jump_d2_d1"] = (feat["hwsd2_d2_clay"] - feat["hwsd2_d1_clay"]).astype(np.float32)
feat["hwsd2_clay_jump_d5_d2"] = (feat["hwsd2_d5_clay"] - feat["hwsd2_d2_clay"]).astype(np.float32)
feat["hwsd2_clay_jump_d6_d3"] = (feat["hwsd2_d6_clay"] - feat["hwsd2_d3_clay"]).astype(np.float32)
feat["hwsd2_bd_jump_d2_d1"]   = (feat["hwsd2_d2_bulk"] - feat["hwsd2_d1_bulk"]).astype(np.float32)
feat["hwsd2_bd_jump_d6_d2"]   = (feat["hwsd2_d6_bulk"] - feat["hwsd2_d2_bulk"]).astype(np.float32)
feat["hwsd2_coarse_jump_d6_d1"] = (feat["hwsd2_d6_coarse"] - feat["hwsd2_d1_coarse"]).astype(np.float32)
feat["hwsd2_ph_jump_d2_d1"]   = (feat["hwsd2_d2_ph_water"] - feat["hwsd2_d1_ph_water"]).astype(np.float32)
feat["hwsd2_ph_jump_d6_d1"]   = (feat["hwsd2_d6_ph_water"] - feat["hwsd2_d1_ph_water"]).astype(np.float32)
# Exact HWSD2 deepest valid soil layer depth (proxy for Solum/Regolith thickness!)
has_d = np.column_stack([feat[f"hwsd2_d{k}_bulk"].notna().to_numpy(int) for k in range(1, 8)])
d_bots = np.array([20, 40, 60, 80, 100, 150, 200], dtype=np.float32)
feat["hwsd2_max_layer_depth_cm"] = np.where(has_d.sum(1) > 0, (has_d * d_bots).max(1), np.nan).astype(np.float32)

# Exact OC half-decay z50
z_h = np.array([10.0, 30.0, 50.0, 70.0])
oc_mat = np.column_stack([oc1, oc2, oc3, oc4])
z50_h = np.full(len(feat), np.nan, dtype=np.float32)
for i in range(len(feat)):
    row = oc_mat[i]
    if np.isfinite(row[0]) and row[0] > 0:
        half = 0.5 * row[0]
        found = False
        for k in range(3):
            if np.isfinite(row[k]) and np.isfinite(row[k+1]) and row[k] >= half >= row[k+1]:
                z50_h[i] = z_h[k] + (row[k] - half) / max(row[k] - row[k+1], 1e-5) * (z_h[k+1] - z_h[k])
                found = True; break
        if not found and np.isfinite(row[3]) and row[3] > half:
            z50_h[i] = 75.0
feat["hwsd2_oc_z50_cm"] = z50_h

C01_COLS = ["hwsd2_d1_org_carbon", "hwsd2_oc_z50_cm", "hwsd2_d1_clay", "hwsd2_d5_clay",
            "hwsd2_cw_root_depth", "hwsd2_cw_awc", "hwsd2_max_layer_depth_cm"]
feat_lut = {c: feat[c].to_dict() for c in C01_COLS}
c01_cache = {}
for k, ok in uniq_cells.items():
    if len(ok) == 0:
        c01_cache[k] = [np.nan] * len(C01_COLS)
    else:
        vu, cu = np.unique(ok, return_counts=True)
        row_c = []
        for c in C01_COLS:
            lut = feat_lut[c]
            v = np.array([lut.get(int(u), np.nan) for u in vu], dtype=np.float64)
            m = np.isfinite(v)
            row_c.append(float(np.sum(v[m] * cu[m]) / np.sum(cu[m])) if m.any() else np.nan)
        c01_cache[k] = row_c
c01_mat = np.array([c01_cache[(int(cell_r0[i]), int(cell_c0[i]))] for i in range(NU)], dtype=np.float32)

out_h = pd.DataFrame({"profile_id": unified["profile_id"].values, "hwsd2_smu_id": smu_id})
out_h = out_h.merge(feat.reset_index(), left_on="hwsd2_smu_id", right_on="HWSD2_SMU_ID", how="left").drop(columns=["HWSD2_SMU_ID"])
for j, c in enumerate(C01_COLS):
    out_h[f"{c}_c01mean"] = c01_mat[:, j]
out_h.to_parquet(OUT / "stage10_hwsd2_all.parquet", index=False)
print(f"DONE Step 1! Saved stage10_hwsd2_all.parquet shape={out_h.shape} (with D1..D7 0-200cm!) in {time.time()-t0:.1f}s!", flush=True)
