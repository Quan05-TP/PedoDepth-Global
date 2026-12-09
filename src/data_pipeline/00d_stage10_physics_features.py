"""
Global Stage 10 — Step 4 (~60s): Build Unified 72,921-Profile Master Table + Dual (A & S) Pedogenesis Physics Engine
====================================================================================================================
Merges ALL Stage 9 + Stage 10 datasets onto stage10_unified_profiles.parquet (72,921 profiles:
26,675 bench train + 26,254 extra WoSIS + 5,037 extra KSSL + 5,578 val + 9,377 test):
  - Stage 9 core (enhanced 164, CRU/LUH2/GUM, global MCD43A4 optical, Africa iSDAsoil 30m, NA gNATSGO/SOLUS100/3DEP/CopDEM/MODIS)
  - Stage 10 NEW Earth-System: Global WTD (Zenodo 7538161), Global Aquifer, Canada 500m Bedrock,
    FAO HWSD v2.0 D1..D7 (0-200cm!), OpenLandMap 0-200cm Deep Soil, Top 24 Global WRB 2020 Probs,
    MERIT-DEM Geomorphology, Landscape Degradation, ESA CCI 1992-2015 Land-Use Change
  - Stage 10 NEW 0.1-deg High-Res 2D CopDEM-90m + WorldCover-10m Cell Patch Features (42 cols!)
Builds Dual-Target Pedogenesis Physics (CLORPT + Heimsath 1997 + Norton 2014 + WTD Hydric + Soil Age + Catena)
and Protocol-Harmonized A_cm_harm & S_solum_cm_harm strictly calibrated to Benchmark Train (26,675)!
"""
from pathlib import Path
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
EXP = ROOT / "na_a_gemini_20261126"
S9 = EXP / "global_stage9"
MEGA = EXP / "mega_all_data"
SP = EXP / "single_point_push"
ENRICH = EXP / "enrich"
OUT = EXP / "global_stage10"

print("[Step 4] Loading stage10_unified_profiles.parquet (72,921 profiles)...", flush=True)
df = pd.read_parquet(OUT / "stage10_unified_profiles.parquet")
df["profile_id"] = df["profile_id"].astype(str)
N = len(df)

def merge_tab(main_df, path, tag, drop_cols=(), only_cols=None, min_cov=0.01):
    if not path.exists():
        print(f"  [SKIP missing] {tag}: {path}", flush=True)
        return main_df, []
    sub = pd.read_parquet(path)
    sub["profile_id"] = sub["profile_id"].astype(str)
    sub = sub.drop_duplicates("profile_id", keep="first")
    cand = [c for c in sub.columns if c != "profile_id" and c not in drop_cols and c not in main_df.columns]
    if only_cols is not None:
        cand = [c for c in cand if c in only_cols]
    vc = [c for c in cand if sub[c].notna().mean() >= min_cov]
    main_df = main_df.merge(sub[["profile_id"] + vc], on="profile_id", how="left", validate="1:1")
    cov_b = main_df.loc[main_df["split"].isin(["train", "val", "test"]), vc].notna().mean().mean() * 100 if vc else 0.0
    cov_a = main_df[vc].notna().mean().mean() * 100 if vc else 0.0
    print(f"  [MERGE] {tag:26s}: +{len(vc):3d} cols | bench_cov={cov_b:5.1f}% all73k_cov={cov_a:5.1f}%", flush=True)
    return main_df, vc

# 1. Merge ALL NEW Stage 10 Uniform Global Earth-System & 0.1-deg Patch Tables (all 72,921 profiles!)
df, hw_cols    = merge_tab(df, OUT / "stage10_hwsd2_all.parquet", "S10_HWSD2_D1_D7_200cm", drop_cols=("hwsd2_smu_id",))
df, hydro_cols = merge_tab(df, OUT / "stage10_hydro_wtd_aquifer.parquet", "S10_Global_WTD_Aquifer")
df, soil2_cols = merge_tab(df, OUT / "stage10_olm_deep_soil_200cm.parquet", "S10_OLM_DeepSoil_200cm")
df, wrb_cols   = merge_tab(df, OUT / "stage10_wrb2020_probs.parquet", "S10_WRB2020_24Probs")
df, env_cols   = merge_tab(df, OUT / "stage10_olm_env_all.parquet", "S10_OLM_Env_MERIT_CCI")
df, pat_cols   = merge_tab(df, OUT / "stage10_cell01_patch_features.parquet", "S10_01deg_2D_PatchFeats", drop_cols=("cell01_idx",))

# 2. Merge Stage 9 Global Optical + Regional High-Res Tables (Africa iSDAsoil + NA gNATSGO/SOLUS100/3DEP/CopDEM/MODIS!)
#    Note: For KSSL extra rows, also pull matching NA gNATSGO/SOLUS100/MCD43A4/Bedrock from mega_all_data!
df, mcd_cols   = merge_tab(df, S9 / "global_mcd43a4_optical.parquet", "S9_MCD43A4_GlobalOpt")
# Backfill MCD43A4 for KSSL rows if missing
if (MEGA / "enrich_mcd43a4_optical_40k.parquet").exists():
    k_opt = pd.read_parquet(MEGA / "enrich_mcd43a4_optical_40k.parquet").drop_duplicates("profile_id")
    k_opt["profile_id"] = k_opt["profile_id"].astype(str)
    km = df[["profile_id"]].merge(k_opt, on="profile_id", how="left")
    for c in mcd_cols:
        if c in km.columns:
            df[c] = df[c].fillna(km[c])

df, isda_cols  = merge_tab(df, S9 / "global_isdasoil_africa.parquet", "S9_iSDAsoil_Africa_30m")

# Combine WoSIS + KSSL gNATSGO 30m cleanly!
w_gn = pd.read_parquet(SP / "enrich_gnatsgo_30m.parquet"); k_gn = pd.read_parquet(MEGA / "kssl_new_gnatsgo_30m.parquet")
w_gn["profile_id"] = w_gn["profile_id"].astype(str); k_gn["profile_id"] = k_gn["profile_id"].astype(str)
g_sh = [c for c in w_gn.columns if c in k_gn.columns and c != "gn_mukey"]
gn_all = pd.concat([w_gn[g_sh], k_gn[g_sh]], ignore_index=True).drop_duplicates("profile_id")
# Also bring benchmark-only extra gNATSGO columns
gn_extra = [c for c in w_gn.columns if c not in g_sh and c != "gn_mukey"]
gn_full = gn_all.merge(w_gn[["profile_id"] + gn_extra].drop_duplicates("profile_id"), on="profile_id", how="left")
gn_tmp_p = OUT / "_tmp_gn_all.parquet"
gn_full.to_parquet(gn_tmp_p, index=False)
df, gn_cols = merge_tab(df, gn_tmp_p, "S9_NA_gNATSGO_30m_All")
gn_tmp_p.unlink(missing_ok=True)

df, sol_cols   = merge_tab(df, MEGA / "enrich_solus100_40k.parquet", "S9_NA_SOLUS100_2024")
df, bdt_cols   = merge_tab(df, MEGA / "enrich_isric_bedrock_40k.parquet", "S9_NA_ISRIC_Bedrock")
df, d10_cols   = merge_tab(df, SP / "enrich_3dep_10m.parquet", "S9_NA_3DEP_10m_LiDAR")
df, cop_cols   = merge_tab(df, ENRICH / "enrich_copdem_30m.parquet", "S9_NA_CopDEM_30m")
df, mod_cols   = merge_tab(df, ENRICH / "enrich_pc_modis_biomass.parquet", "S9_NA_PC_MODIS_NPP")

# Also load Stage 9 OOB P(Ap|X) for benchmark (and backfill extra rows via simple worldcover/crop proxy!)
s9_m = pd.read_parquet(S9 / "global_stage9_master.parquet", columns=["profile_id", "oob_p_ap", "oob_S_solum_cm", "oob_S_has_E", "oob_S_CR_top_cm", "oob_na_kssl_A_cm", "oob_na_kssl_S_cm"])
s9_m["profile_id"] = s9_m["profile_id"].astype(str)
df = df.merge(s9_m, on="profile_id", how="left", validate="1:1")
df["oob_p_ap_filled"] = df["oob_p_ap"].fillna(np.clip(df["wc01_crop"].fillna(0.2) * 0.8 + 0.1, 0.05, 0.95)).astype(np.float32)

# ==============================================================================
# DUAL-TARGET (A-LAYER & S-LAYER) EARTH-SYSTEM PEDOGENESIS PHYSICS ENGINE!
# ==============================================================================
print("\n[2/4] Engineering Dual-Target (A & S) Pedogenesis Physics (CLORPT + Heimsath + Norton + WTD + Catena)...", flush=True)
phys_cols = []
def add_p(name, arr):
    a = np.asarray(arr, dtype=np.float32)
    a[~np.isfinite(a)] = np.nan
    df[name] = a
    phys_cols.append(name)

def gcol(name, default=np.nan):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(np.float64)
    return np.full(N, default, dtype=np.float64)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

# Unified Climate Inputs (works for ALL 72,921 rows including extra WoSIS + KSSL via OLM LST/SM2RAIN fallback!)
bio01 = gcol("chelsa_bio01_local_monthly_derived")
cru_tmp = gcol("cru_tmp")
lst_mean = 0.5 * (gcol("olm_lst_jan_day") + gcol("olm_lst_jul_day")) * 0.02 - 273.15
med_b1 = float(np.nanmedian(bio01)) if np.isfinite(bio01).any() else 12.0
mat_c = (bio01 - 273.15) if med_b1 > 200 else (bio01 / 10.0 if abs(med_b1) > 60 else bio01)
mat_c = np.where(np.isfinite(mat_c), mat_c, np.where(np.isfinite(cru_tmp), cru_tmp, lst_mean))
T_K = np.clip(np.where(np.isfinite(mat_c), mat_c, 14.0) + 273.15, 240.0, 320.0)

bio12 = gcol("chelsa_bio12_local_monthly_derived")
cru_pre = gcol("cru_pre")
sm2_ann = (np.nan_to_num(gcol("olm_sm2rain_jan"), nan=50.0) + np.nan_to_num(gcol("olm_sm2rain_jul"), nan=50.0)) * 6.0
map_mm = np.where(np.isfinite(bio12) & (bio12 >= 0), bio12, np.where(np.isfinite(cru_pre) & (cru_pre >= 0), cru_pre, sm2_ann))
map_mm = np.clip(map_mm, 5.0, 12000.0)
map_m = map_mm / 1000.0

pet_raw = gcol("cru_pet")
med_pet = float(np.nanmedian(pet_raw)) if np.isfinite(pet_raw).any() else 1000.0
pet_ann = pet_raw * 365.0 if med_pet < 20.0 else (pet_raw * 12.0 if med_pet < 250.0 else pet_raw)
# Thornthwaite fallback when CRU PET is missing on KSSL rows
pet_fb = np.clip(600.0 + 45.0 * np.maximum(T_K - 273.15, 0.0), 200.0, 2500.0)
pet_ann = np.clip(np.where(np.isfinite(pet_ann), pet_ann, pet_fb), 50.0, 5000.0)

# 1) Norton (2014) Chemical Weathering P0 & Leaching Surplus (core driver of S-layer Solum!)
R_GAS = 8.31446e-3
arrh_weath = np.clip(np.exp(-(77.0 / R_GAS) * (1.0 / T_K - 1.0 / 283.15)), 0.005, 80.0)
P0_norton = map_m * arrh_weath
P_eff = np.maximum(map_mm - 0.5 * pet_ann, 10.0) / 1000.0
P0_leach = P_eff * arrh_weath
aridity = pet_ann / (map_mm + 20.0)

add_p("phys_arrh_weathering", arrh_weath)
add_p("phys_log_P0_norton", np.log1p(P0_norton))
add_p("phys_log_P0_leaching", np.log1p(P0_leach))
add_p("phys_aridity_index", aridity)
add_p("phys_log_aridity", np.log(np.clip(aridity, 0.05, 50.0)))
add_p("phys_water_surplus_mm", map_mm - pet_ann)

# 2) Heimsath (1997) + High-Res 0.1-deg CopDEM-90m Hillslope / Hypsometric / Catena Dynamics!
slp_pt = np.where(np.isfinite(gcol("pt01_slp")), gcol("pt01_slp"),
                  np.where(np.isfinite(gcol("geomorpho_slope_deg")), gcol("geomorpho_slope_deg"), gcol("olm_slope_250m")))
slp_pt = np.clip(np.nan_to_num(slp_pt, nan=2.0), 0.0, 65.0)
slp_c01 = np.clip(np.nan_to_num(gcol("dem01_slp_mean"), nan=2.0), 0.0, 65.0)
hi_c01  = np.clip(np.nan_to_num(gcol("dem01_hi"), nan=0.45), 0.0, 1.0)
zrel_pt = np.clip(np.nan_to_num(gcol("pt01_z_rel"), nan=0.5), 0.0, 1.0)
relief  = np.clip(np.nan_to_num(gcol("dem01_z_relief"), nan=30.0), 0.0, 4000.0)
curv_pt = np.nan_to_num(gcol("pt01_curv"), nan=0.0)
mrvbf   = np.nan_to_num(gcol("olm_mrvbf_250m"), nan=2.5)
gum_all = np.nan_to_num(gcol("gum_5km_alluvial"), nan=0.0)
gum_gla = np.nan_to_num(gcol("gum_5km_glacial"), nan=0.0)
gum_aeo = np.nan_to_num(gcol("gum_5km_aeolian"), nan=0.0)

fapar = np.clip(np.nan_to_num(gcol("olm_fapar_ann_250m"), nan=100.0) / 250.0, 0.02, 1.0)
wc_tree = np.nan_to_num(gcol("wc01_tree"), nan=0.2)
wc_gras = np.nan_to_num(gcol("wc01_grass"), nan=0.2)
wc_crop = np.nan_to_num(gcol("wc01_crop"), nan=0.2)
wc_bare = np.nan_to_num(gcol("wc01_bare"), nan=0.05)

E_diff = np.abs(np.minimum(curv_pt, 0.0)) * 2.0 + 0.03 * slp_pt + 0.05
veg_prot = np.clip(fapar * (1.0 - 0.5 * wc_crop) + 0.3 * wc_tree, 0.05, 0.98)
E_water = (map_m ** 1.25) * (np.sin(np.radians(slp_pt)) ** 1.2 + 0.005) * (1.15 - veg_prot)
E_water_c01 = (map_m ** 1.25) * (np.sin(np.radians(slp_c01)) ** 1.2 + 0.005) * (1.15 - veg_prot)

heq_diff  = 50.0 * np.log((P0_norton + 0.05) / (E_diff + 0.05))
heq_water = 50.0 * np.log((P0_norton + 0.05) / (E_water + 0.02))
heq_c01   = 50.0 * np.log((P0_norton + 0.05) / (E_water_c01 + 0.02))

sed_frac = np.clip(gum_all + gum_gla + gum_aeo, 0.0, 1.0)
is_erosional    = (1.0 - sed_frac) * sigmoid((slp_pt - 2.0) / 1.5) * sigmoid((3.0 - mrvbf) / 1.2)
is_depositional = np.clip(gum_all + gum_aeo, 0.0, 1.0) * sigmoid((mrvbf - 2.0) / 1.2)

add_p("phys_E_water_pt", E_water)
add_p("phys_E_water_c01", E_water_c01)
add_p("phys_heimsath_heq_diff", heq_diff)
add_p("phys_heimsath_heq_water", heq_water)
add_p("phys_heimsath_heq_c01", heq_c01)
add_p("phys_is_erosional", is_erosional)
add_p("phys_is_depositional", is_depositional)
add_p("phys_heimsath_gated", is_erosional * heq_diff)

# 3) NEW S-LAYER (SOLUM) PEDOGENESIS PHYSICS: Soil Age (Jenny t), Water-Table Aerobic Cap, Deep B->C Weathering!
eq_dens = np.nan_to_num(gcol("olm_eq_dens_1km"), nan=0.0)
# Unglaciated, tectonically stable, mature low-HI peneplain = ancient ultra-deep solum!
soil_age_idx = (1.0 - 0.8 * gum_gla) * (1.0 - 0.4 * gum_all) * (1.1 - hi_c01) * np.exp(-0.15 * np.log1p(np.maximum(eq_dens, 0.0)))
add_p("phys_S_soil_age_index", soil_age_idx)
add_p("phys_S_weathering_x_age", np.log1p(P0_leach) * soil_age_idx)
add_p("phys_S_catena_colluvial", (1.0 - zrel_pt) * np.log1p(relief))

wtd_m = gcol("wtd_mean_m")
wtd_cm = np.clip(np.where(np.isfinite(wtd_m), wtd_m * 100.0, 500.0), 5.0, 2500.0)
wtd_hyd = np.nan_to_num(gcol("wtd_hydric_prob"), nan=0.1)
hw_maxd = np.nan_to_num(gcol("hwsd2_max_layer_depth_cm"), nan=150.0)
add_p("phys_S_aerobic_wtd_cap", np.minimum(wtd_cm, hw_maxd))
add_p("phys_S_wtd_minus_heq", np.log1p(wtd_cm) - 0.02 * heq_diff)
add_p("phys_S_wrb_deep_minus_shallow", gcol("wrb_sum_deep_weathered") - gcol("wrb_sum_shallow_rock"))
add_p("phys_S_leaching_x_clay_peak", np.log1p(P0_leach) * np.nan_to_num(gcol("olm_clay_peak_depth_cm"), nan=60.0))

# 4) A-LAYER CARBON–MINERALIZATION–HYDRIC–EROSION BALANCE!
root_alloc = 0.5 + 1.1 * wc_gras + 0.45 * wc_crop - 0.35 * wc_tree - 0.4 * wc_bare
root_input = np.clip(fapar * root_alloc, 0.02, 3.0)
arrh_decomp = np.clip(np.exp(-(55.0 / R_GAS) * (1.0 / T_K - 1.0 / 283.15)), 0.01, 30.0)
# Anaerobic suppression of decomposition when groundwater table is shallow (hydric/mollic/histic A!)
A_decomp = arrh_decomp * (map_mm / (map_mm + 400.0)) * (1.0 - 0.65 * wtd_hyd)
add_p("phys_A_root_input", root_input)
add_p("phys_A_decomp_hydric", A_decomp)
add_p("phys_A_C_balance_hydric", np.log((root_input + 0.05) / (A_decomp + 0.05)))
add_p("phys_A_C_erod_balance", np.log((root_input + 0.05) / (A_decomp + 2.0 * E_water + 0.05)))
add_p("phys_A_hydric_x_root", wtd_hyd * root_input)
add_p("phys_A_crop_x_erosion_c01", wc_crop * np.log1p(E_water_c01 * 100.0))
add_p("phys_A_degrad_x_crop", np.nan_to_num(gcol("olm_degrad_sil_9km"), nan=0.0) * wc_crop)

# Pedogenic Mollisol & Podzol indices + Multi-Source Consensus z50!
ph0 = np.where(np.isfinite(gcol("hwsd2_d1_ph_water")), gcol("hwsd2_d1_ph_water"), gcol("olm_sol_ph_0cm") / 10.0)
cl0 = np.where(np.isfinite(gcol("hwsd2_d1_clay")), gcol("hwsd2_d1_clay"), gcol("olm_sol_clay_0cm"))
sa0 = np.where(np.isfinite(gcol("hwsd2_d1_sand")), gcol("hwsd2_d1_sand"), gcol("olm_sol_sand_0cm"))
ph_neut = np.exp(-0.5 * ((np.nan_to_num(ph0, nan=6.5) - 7.0) / 1.0) ** 2)
arid_opt = np.exp(-0.5 * ((np.clip(aridity, 0.1, 10.0) - 1.2) / 0.85) ** 2)
add_p("phys_A_mollisol_idx", (wc_gras + 0.6 * wc_crop + 0.15) * ph_neut * (np.nan_to_num(cl0, nan=20.0) / 30.0) * arid_opt)
add_p("phys_A_podzol_idx", (np.maximum(map_mm - pet_ann, 0.0) / 1000.0) * np.maximum(6.2 - np.nan_to_num(ph0, nan=6.5), 0.0) * (np.nan_to_num(sa0, nan=40.0) / 60.0) * (wc_tree + 0.2))
add_p("phys_A_wrb_mollic_minus_eluviated", gcol("wrb_sum_deep_mollic") - gcol("wrb_sum_eluviated_E"))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    z50_s = np.column_stack([gcol("hwsd2_oc_z50_cm"), gcol("olm_soc_z50_cm")])
    add_p("cons_z50_mean", np.nanmean(z50_s, axis=1))
    add_p("diff_hwsd_olm_z50", gcol("hwsd2_oc_z50_cm") - gcol("olm_soc_z50_cm"))

# Regional high-res interactions (Track G2!)
reg_inter = []
def add_r(name, arr):
    a = np.asarray(arr, dtype=np.float32); a[~np.isfinite(a)] = np.nan
    df[name] = a; reg_inter.append(name)

sol_z50, isda_z50 = gcol("solus_soc_z50_cm"), gcol("isda_oc_z50_cm")
add_r("reg_best_z50_cm", np.where(np.isfinite(sol_z50), sol_z50, np.where(np.isfinite(isda_z50), isda_z50, gcol("cons_z50_mean"))))
bdt_all = np.where(np.isfinite(gcol("isric_bdticm_cm")), gcol("isric_bdticm_cm"),
                   np.where(np.isfinite(gcol("ca_dtb_m")), gcol("ca_dtb_m") * 100.0,
                            np.where(np.isfinite(gcol("isda_bdr_mean")), gcol("isda_bdr_mean"), hw_maxd)))
add_r("reg_best_bedrock_log", np.log1p(np.maximum(bdt_all, 0.0)))
add_r("reg_best_bedrock_minus_heq", np.log1p(np.maximum(bdt_all, 0.0)) - 0.02 * heq_diff)

gn_a = gcol("gn_ch_cw_a_cm")
if np.isfinite(gn_a).any():
    add_r("reg_gn_minus_solus_z50", gn_a - sol_z50)
    add_r("reg_gn_minus_hwsd_z50",  gn_a - gcol("hwsd2_oc_z50_cm"))
    add_r("reg_gn_x_mcd_dark",      gn_a * gcol("mcd_spr_soc_darkness"))
if np.isfinite(isda_z50).any():
    add_r("reg_isda_minus_hwsd_z50", isda_z50 - gcol("hwsd2_oc_z50_cm"))
    add_r("reg_isda_minus_olm_z50",  isda_z50 - gcol("olm_soc_z50_cm"))

# ==============================================================================
# [3/4] PROTOCOL HARMONIZATION OF EXTRA MEASURED PROFILES (STRICTLY TO BENCHMARK TRAIN!)
# ==============================================================================
print("\n[3/4] Ap-Stratified Quantile Harmonization of Extra WoSIS & KSSL strictly to Benchmark Train (26,675)...", flush=True)
tr_b  = df["split"].eq("train").to_numpy()
tr_ew = df["split"].eq("train_extra_wosis").to_numpy()
tr_ks = df["split"].eq("train_extra_kssl").to_numpy()

# Source domain indicator (0 for ALL benchmark train/val/test, 1 for extra WoSIS, 2 for KSSL!)
df["src_is_extra_wosis"] = tr_ew.astype(np.float32)
df["src_is_extra_kssl"]  = tr_ks.astype(np.float32)

# Harmonize A_cm (stratified by has_ap AND continent where sufficient!)
yA_h = df["A_cm"].to_numpy(np.float64).copy()
ap_v = df["has_ap"].fillna(0).to_numpy(int)
for src_m, tag in [(tr_ew, "extra_wosis"), (tr_ks, "extra_kssl")]:
    for ap_flag in (0, 1):
        ref = np.sort(yA_h[tr_b & (ap_v == ap_flag) & np.isfinite(yA_h)])
        idx = np.flatnonzero(src_m & (ap_v == ap_flag) & np.isfinite(yA_h))
        if len(idx) >= 20:
            rk = (rankdata(yA_h[idx], method="average") - 0.5) / len(idx)
            yA_h[idx] = np.quantile(ref, np.clip(rk, 0.001, 0.999))
df["A_cm_harm"] = yA_h.astype(np.float32)

# Harmonize S_solum_cm strictly to benchmark train S_solum_cm distribution!
yS_h = df["S_solum_cm"].to_numpy(np.float64).copy()
ref_S = np.sort(yS_h[tr_b & np.isfinite(yS_h)])
for src_m, tag in [(tr_ew, "extra_wosis"), (tr_ks, "extra_kssl")]:
    idx = np.flatnonzero(src_m & np.isfinite(yS_h))
    if len(idx) >= 20:
        rk = (rankdata(yS_h[idx], method="average") - 0.5) / len(idx)
        yS_h[idx] = np.quantile(ref_S, np.clip(rk, 0.001, 0.999))
df["S_solum_cm_harm"] = yS_h.astype(np.float32)

print(f"  Harmonized A_cm: BenchTr mean={df.loc[tr_b,'A_cm_harm'].mean():.2f} | ExtraWoSIS mean={df.loc[tr_ew,'A_cm_harm'].mean():.2f} | KSSL mean={df.loc[tr_ks,'A_cm_harm'].mean():.2f}", flush=True)
print(f"  Harmonized S_cm: BenchTr mean={df.loc[tr_b,'S_solum_cm_harm'].mean():.2f} | ExtraWoSIS mean={df.loc[tr_ew,'S_solum_cm_harm'].mean():.2f} | KSSL mean={df.loc[tr_ks,'S_solum_cm_harm'].mean():.2f}", flush=True)

# ==============================================================================
# [4/4] Save Stage 10 Master Table & Feature Manifest (ZERO LEAKAGE ASSERTED!)
# ==============================================================================
print("\n[4/4] Saving stage10_master_73k.parquet & stage10_feature_groups.json...", flush=True)
s9_fg = json.loads((S9 / "feature_groups.json").read_text())
base_164 = [c for c in s9_fg["G0_base"] if c in df.columns]
cru_luh_gum = [c for c in df.columns if c.startswith("cru_") or c.startswith("luh2_") or c.startswith("gum_")]
mcd_spr = [c for c in mcd_cols if ("_spr_" in c) or (c == "mcd_bare_soc_darkness")]
mcd_reg = [c for c in mcd_cols if c not in mcd_spr]

EXPLICIT_CATS = set(s9_fg["explicit_cats"]) | {
    "olm_geom_250m", "olm_esacci_lc_1992", "olm_esacci_lc_2015",
    "olm_sol_tex_0cm", "olm_sol_tex_60cm", "olm_sol_tex_200cm", "pt01_wc_class",
}

# Clean Feature Tracks for Controlled Ablation:
#   S10_T0_BaseS9   : Stage 9 equivalent global features
#   S10_T1_EarthSys : + WTD + Aquifer + HWSD2 D1..D7 + OLM 0-200cm + WRB2020 24 Probs + MERIT/Degrad/CCI + Dual A/S Physics
#   S10_T2_Plus01Patch : + 42 High-Res 0.1-deg 2D CopDEM-90m & WorldCover-10m Spatial Patch Features!
#   S10_T3_MegaAll  : + Regional High-Res (Africa iSDAsoil 30m + NA gNATSGO/SOLUS100/3DEP/CopDEM/MODIS/Bedrock + Canada DTB)
#   S10_Aligned73k  : High-coverage features available across ALL 72,921 profiles (for Expanded 58k training!)
T1_global_new = list(dict.fromkeys(
    base_164 + cru_luh_gum + hw_cols + [c for c in hydro_cols if c != "ca_dtb_m"] + soil2_cols + wrb_cols + env_cols + mcd_spr + phys_cols
))
T2_plus_patch = list(dict.fromkeys(T1_global_new + pat_cols))
T3_mega_all   = list(dict.fromkeys(
    T2_plus_patch + (["ca_dtb_m"] if "ca_dtb_m" in df.columns else []) + mcd_reg + isda_cols + gn_cols + sol_cols + bdt_cols + d10_cols + cop_cols + mod_cols + reg_inter
))
# High-coverage aligned columns for Expanded 58k training (drop enhanced-only history/terrain cols that are NaN on KSSL; keep ALL 100%-cov global + regional cols!)
bench_only_na_on_extra = [c for c in T3_mega_all if df.loc[tr_ew | tr_ks, c].notna().mean() < 0.15 and df.loc[tr_b, c].notna().mean() > 0.80]
T_aligned_73k = [c for c in T3_mega_all if c not in bench_only_na_on_extra] + ["src_is_extra_wosis", "src_is_extra_kssl"]

# Also provide NO-COORDS biophysical track for sparse continents!
COORD_COLS = {"latitude", "longitude", "coord_x", "coord_y", "coord_z"}
T2_nocoords = [c for c in T2_plus_patch if c not in COORD_COLS]

FORBIDDEN = {"A_cm", "A_cm_harm", "A_lower_cm", "A_top_cm", "A_bottom_cm", "A_status", "A_reason", "A_horizon_names", "A_layer_ids", "A_boundary_name",
             "O_cm", "O_lower_cm", "O_top_cm", "O_bottom_cm", "O_status", "O_reason", "O_horizon_names", "O_layer_ids", "O_boundary_name",
             "legacy_A_depth_cm", "S_solum_cm", "S_solum_cm_harm", "S_B_thk_cm", "S_E_thk_cm", "S_has_E", "S_has_B", "S_CR_top_cm", "S_A_frac", "has_ap",
             "layer_count", "unique_layer_count", "profile_id", "profile_code", "dataset_id", "site_id", "split", "source", "cv_fold", "cell01",
             "spatial_component", "spatial_block", "spatial_site_group", "country_name", "continent", "region", "positional_uncertainty",
             "oob_na_kssl_A_cm", "oob_na_kssl_S_cm", "oob_S_solum_cm", "oob_S_has_E", "oob_S_CR_top_cm"}

groups = {
    "T0_Frozen_164": base_164,
    "T0b_Stage9_Uniform_Equiv": [c for c in s9_fg.get("G1_uniform", base_164) if c in df.columns],
    "T1_Global_EarthSys": T1_global_new,
    "T2_Global_Plus01Patch": T2_plus_patch,
    "T2_Global_NoCoords": T2_nocoords,
    "T3_MegaAll_Bench": T3_mega_all,
    "T4_MegaAll_PlusS9OOB": list(dict.fromkeys(T3_mega_all + ["oob_p_ap", "oob_na_kssl_A_cm", "oob_na_kssl_S_cm"])),
    "T5_Expanded73k_Aligned": T_aligned_73k,
    "T5_Expanded73k_NoCoords": [c for c in T_aligned_73k if c not in COORD_COLS],
    "patch_cols_49": pat_cols,
    "explicit_cats": sorted(list(EXPLICIT_CATS)),
}
for k, cols in groups.items():
    if k.startswith("T"):
        bad_c = (set(cols) & FORBIDDEN) - ({"oob_na_kssl_A_cm", "oob_na_kssl_S_cm"} if k == "T4_MegaAll_PlusS9OOB" else set())
        assert not bad_c, f"LEAKAGE in {k}: {bad_c}"
        print(f"  {k:26s}: {len(cols):4d} cols (LEAKAGE CHECK OK!)", flush=True)

(OUT / "stage10_feature_groups.json").write_text(json.dumps(groups, indent=2))
df.to_parquet(OUT / "stage10_master_73k.parquet", index=False)
print(f"DONE Step 4! Saved stage10_master_73k.parquet shape={df.shape} in {time.time()-t0:.1f}s!", flush=True)
