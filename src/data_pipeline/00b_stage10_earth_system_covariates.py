"""
Global Stage 10 — Step 2 (FAST ~4 min, Parallel Wasabi S3 COGs + Concurrent Zenodo Hydro Downloads):
Extracts ALL newly discovered Earth-System, Hydrogeological, Deep-Solum (0-200cm), WRB-2020 Pedogenic,
and Land-Use-Change covariates uniformly for ALL 72,921 unified global profiles!
  - Background Concurrent Zenodo Threads:
      1) Zenodo 7538161: Global 1km Water Table Depth (wtd_mean_m + 0.1-deg mean + hydric prob)
      2) Zenodo 10631421: Global 0.5-deg Aquifer Porosity & Permeability
  - Immediate 14-Thread OpenLandMap Wasabi S3 COGs:
      3) Deep 0-200cm Soil Profiles (0,10,30,60,100,200 cm SOC/BD/Clay/Sand/pH/WC33/Tex + B-to-C Solum jumps & Clay Peak!)
      4) Top 24 Global WRB 2020 1km Continuous Soil-Class Probabilities + 5 Pedogenic Regime Sums!
      5) Full MERIT-DEM Geomorphology (incl. CTI, Profile Curvature, Convergence, MRVBF, TWI, Slope, Rough, VRM, Geom)
         + Landscape Degradation + ESA CCI (1992->2015) & HILDA (1960->2015) Land-Use Change + Core Env!
"""
import os
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
os.environ["GDAL_HTTP_TIMEOUT"] = "60"
os.environ["GDAL_HTTP_MAX_RETRY"] = "4"
os.environ["GDAL_HTTP_RETRY_DELAY"] = "3"
os.environ["VSI_CACHE"] = "TRUE"

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re
import time
import threading
import requests
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage10"
DL_DIR = OUT / "downloads"
DL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(OUT / "stage10_unified_profiles.parquet", columns=["profile_id", "latitude", "longitude", "continent", "split"])
df["profile_id"] = df["profile_id"].astype(str)
lats = df["latitude"].to_numpy(np.float64)
lons = df["longitude"].to_numpy(np.float64)
N = len(df)
print(f"[Step 2] Extracting Earth-System & Deep-Solum covariates for ALL {N:,} unified global profiles...", flush=True)

def sample_arr(arr, rr, cc, win_r=1, is_cat=False, want_c01=True):
    H, W = arr.shape
    pt = arr[rr, cc].astype(np.float32)
    bad = np.flatnonzero(~np.isfinite(pt))
    for i in bad:
        r, c = int(rr[i]), int(cc[i])
        p = arr[max(0, r-1):min(H, r+2), max(0, c-1):min(W, c+2)]
        ok = p[np.isfinite(p)]
        if len(ok) > 0:
            if is_cat:
                vals, cnts = np.unique(ok, return_counts=True)
                pt[i] = float(vals[np.argmax(cnts)])
            else:
                pt[i] = float(np.mean(ok))
    c01 = None
    if want_c01 and not is_cat:
        c01 = np.full(len(rr), np.nan, dtype=np.float32)
        for i in range(len(rr)):
            r, c = int(rr[i]), int(cc[i])
            p = arr[max(0, r-win_r):min(H, r+win_r+1), max(0, c-win_r):min(W, c+win_r+1)]
            ok = p[np.isfinite(p)]
            if len(ok) > 0:
                c01[i] = float(np.mean(ok))
    return pt, c01

# ==============================================================================
# BACKGROUND THREADS: Parallel Zenodo Downloads (Global WTD 28.9MB + Global Aquifer 11.0MB)
# Atomic .part -> rename so truncated files are never reused!
# ==============================================================================
def download_atomic(url, dest_path, expected_min_bytes):
    if dest_path.exists() and dest_path.stat().st_size >= expected_min_bytes:
        print(f"  [Zenodo Cached] {dest_path.name} ({dest_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return True
    part = dest_path.with_suffix(dest_path.suffix + ".part")
    for att in range(2):
        try:
            t1 = time.time()
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code == 200:
                    tot = 0
                    with open(part, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 128):
                            if chunk:
                                f.write(chunk)
                                tot += len(chunk)
                    if tot >= expected_min_bytes:
                        part.replace(dest_path)
                        print(f"  [Zenodo OK {time.time()-t1:.1f}s] {dest_path.name} ({tot/1e6:.1f} MB)", flush=True)
                        return True
        except Exception as e:
            print(f"  [Zenodo retry {att+1}] {dest_path.name}: {str(e)[:70]}", flush=True)
            time.sleep(2.0)
    return False

# Remove any incomplete earlier partial WTD download (< 28 MB)
wtd_fp = DL_DIR / "MeanWaterTabelDepth_meter-from-land-surface.tif"
if wtd_fp.exists() and wtd_fp.stat().st_size < 28_000_000:
    wtd_fp.unlink()
aq_fp = DL_DIR / "aquifer_properties.csv"

zen_status = {}
def bg_dl(key, url, fp, min_b):
    zen_status[key] = download_atomic(url, fp, min_b)

zen_threads = [
    threading.Thread(target=bg_dl, args=("wtd", "https://zenodo.org/api/records/7538161/files/MeanWaterTabelDepth_meter-from-land-surface.tif/content", wtd_fp, 28_000_000), daemon=True),
    threading.Thread(target=bg_dl, args=("aq",  "https://zenodo.org/api/records/10631421/files/aquifer_properties.csv/content", aq_fp, 10_000_000), daemon=True),
]
for th in zen_threads:
    th.start()
print("[BG] Launched concurrent Zenodo downloads (Global 1km WTD 28.9MB + Global Aquifer 11.0MB) while OpenLandMap streams!", flush=True)

# ==============================================================================
# PART 1: OpenLandMap Deep 0-200cm Soil Profiles (14 threads!)
# ==============================================================================
OLM_BASE = "https://s3.eu-central-1.wasabisys.com/openlandmap"

def fetch_olm(spec):
    cname, s3_key, is_cat, want_c01 = spec
    url = f"/vsicurl/{OLM_BASE}/{s3_key}"
    t1 = time.time()
    for att in range(4):
        try:
            with rasterio.open(url) as probe:
                W0 = probe.width
                ovs = probe.overviews(1)
            ov_idx = None
            if len(ovs) > 0:
                widths = [W0 / f for f in ovs]
                cand = [i for i, w in enumerate(widths) if w <= 11000]
                ov_idx = cand[0] if cand else (len(ovs) - 1)
            kw = {"overview_level": ov_idx} if ov_idx is not None else {}
            with rasterio.open(url, **kw) as src:
                arr = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    arr[arr == src.nodata] = np.nan
                if is_cat:
                    arr[arr <= 0] = np.nan
                else:
                    if src.dtypes[0] == "uint8":
                        arr[arr >= 255] = np.nan
                    elif src.dtypes[0] in ("int16", "uint16"):
                        arr[(arr >= 32767) | (arr <= -32767)] = np.nan
                rr, cc = rasterio.transform.rowcol(src.transform, lons, lats)
                rr = np.clip(np.asarray(rr, dtype=np.int64), 0, src.height - 1)
                cc = np.clip(np.asarray(cc, dtype=np.int64), 0, src.width - 1)
                pt, c01 = sample_arr(arr, rr, cc, win_r=1, is_cat=is_cat, want_c01=want_c01)
                out = {cname: pt}
                if c01 is not None:
                    out[f"{cname}_c01"] = c01
                print(f"  [OLM {time.time()-t1:4.1f}s] {cname:26s} sh={arr.shape} cov={np.isfinite(pt).mean()*100:5.1f}%", flush=True)
                return out
        except Exception as e:
            if att == 3:
                print(f"  [OLM FAIL] {cname}: {str(e)[:80]}", flush=True)
                return {cname: np.full(N, np.nan, dtype=np.float32)}
            time.sleep(3.0 * (att + 1))

print("\n=== [1/4] Streaming OpenLandMap 0-200cm Deep Soil Profiles (14 threads) ===", flush=True)
SOIL_SPECS = [
    ("olm_sol_grtgroup_250m", "predicted250m/sol_grtgroup_usda.soiltax_c_250m_s0..0cm_1950..2017_v0.2.tif", True, False),
    ("olm_sol_ocs30_250m",    "predicted250m/ldg_organic.carbon.stock_msa.kgm2_td_250m_b0..30cm_2001..2015_v0.2.tif", False, True),
]
for z in ["0", "10", "30", "60", "100", "200"]:
    dt = f"b{z}..{z}cm"
    SOIL_SPECS.append((f"olm_sol_soc_{z}cm", f"predicted250m/sol_organic.carbon_usda.6a1c_m_250m_{dt}_1950..2017_v0.2.tif", False, z in ("0", "30")))
    if z in ("0", "30", "60", "100", "200"):
        SOIL_SPECS.append((f"olm_sol_bd_{z}cm",   f"predicted250m/sol_bulkdens.fineearth_usda.4a1h_m_250m_{dt}_1950..2017_v0.2.tif", False, z == "100"))
        SOIL_SPECS.append((f"olm_sol_clay_{z}cm", f"predicted250m/sol_clay.wfraction_usda.3a1a1a_m_250m_{dt}_1950..2017_v0.2.tif", False, z in ("0", "100")))
        SOIL_SPECS.append((f"olm_sol_sand_{z}cm", f"predicted250m/sol_sand.wfraction_usda.3a1a1a_m_250m_{dt}_1950..2017_v0.2.tif", False, False))
        SOIL_SPECS.append((f"olm_sol_ph_{z}cm",   f"predicted250m/sol_ph.h2o_usda.4c1a2a_m_250m_{dt}_1950..2017_v0.2.tif", False, False))
        SOIL_SPECS.append((f"olm_sol_wc33_{z}cm", f"predicted250m/sol_watercontent.33kPa_usda.4b1c_m_250m_{dt}_1950..2017_v0.1.tif", False, False))
    if z in ("0", "60", "200"):
        SOIL_SPECS.append((f"olm_sol_tex_{z}cm",  f"predicted250m/sol_texture.class_usda.tt_m_250m_{dt}_1950..2017_v0.2.tif", True, False))

soil_res = {"profile_id": df["profile_id"].values}
with ThreadPoolExecutor(max_workers=6) as ex:
    for d_o in ex.map(fetch_olm, SOIL_SPECS):
        soil_res.update(d_o)
sdf = pd.DataFrame(soil_res)

def sc(d, name):
    return d[name].to_numpy(np.float64) if name in d.columns else np.full(N, np.nan)

o0, o10, o30, o60, o100, o200 = [sc(sdf, f"olm_sol_soc_{z}cm") for z in ("0", "10", "30", "60", "100", "200")]
sdf["olm_soc_rat_30_0"]     = ((o30 + 1.0) / (o0 + 1.0)).astype(np.float32)
sdf["olm_soc_rat_60_0"]     = ((o60 + 1.0) / (o0 + 1.0)).astype(np.float32)
sdf["olm_soc_rat_100_0"]    = ((o100 + 1.0) / (o0 + 1.0)).astype(np.float32)
sdf["olm_soc_rat_200_0"]    = ((o200 + 1.0) / (o0 + 1.0)).astype(np.float32)
sdf["olm_clay_jump_30_0"]   = (sc(sdf, "olm_sol_clay_30cm")  - sc(sdf, "olm_sol_clay_0cm")).astype(np.float32)
sdf["olm_clay_jump_100_30"] = (sc(sdf, "olm_sol_clay_100cm") - sc(sdf, "olm_sol_clay_30cm")).astype(np.float32)
sdf["olm_clay_jump_200_60"] = (sc(sdf, "olm_sol_clay_200cm") - sc(sdf, "olm_sol_clay_60cm")).astype(np.float32)
sdf["olm_bd_jump_30_0"]     = (sc(sdf, "olm_sol_bd_30cm")    - sc(sdf, "olm_sol_bd_0cm")).astype(np.float32)
sdf["olm_bd_jump_100_30"]   = (sc(sdf, "olm_sol_bd_100cm")   - sc(sdf, "olm_sol_bd_30cm")).astype(np.float32)
sdf["olm_bd_jump_200_60"]   = (sc(sdf, "olm_sol_bd_200cm")   - sc(sdf, "olm_sol_bd_60cm")).astype(np.float32)
sdf["olm_ph_jump_30_0"]     = (sc(sdf, "olm_sol_ph_30cm")    - sc(sdf, "olm_sol_ph_0cm")).astype(np.float32)
sdf["olm_ph_jump_200_30"]   = (sc(sdf, "olm_sol_ph_200cm")   - sc(sdf, "olm_sol_ph_30cm")).astype(np.float32)
sdf["olm_wc33_jump_200_30"] = (sc(sdf, "olm_sol_wc33_200cm") - sc(sdf, "olm_sol_wc33_30cm")).astype(np.float32)
sdf["olm_sand_jump_200_30"] = (sc(sdf, "olm_sol_sand_200cm") - sc(sdf, "olm_sol_sand_30cm")).astype(np.float32)

clay_mat = np.column_stack([sc(sdf, f"olm_sol_clay_{z}cm") for z in ("0", "30", "60", "100", "200")])
z_clay = np.array([0.0, 30.0, 60.0, 100.0, 200.0], dtype=np.float32)
ok_c = np.isfinite(clay_mat).any(axis=1)
peak_idx = np.nanargmax(np.where(np.isfinite(clay_mat), clay_mat, -1.0), axis=1)
sdf["olm_clay_peak_depth_cm"] = np.where(ok_c, z_clay[peak_idx], np.nan).astype(np.float32)
sdf["olm_clay_max_minus_0"]   = (np.nanmax(clay_mat, axis=1) - clay_mat[:, 0]).astype(np.float32)

z_o = np.array([0.0, 10.0, 30.0, 60.0, 100.0, 200.0])
omat = np.column_stack([o0, o10, o30, o60, o100, o200])
oz50 = np.full(N, np.nan, dtype=np.float32)
for i in range(N):
    row = omat[i]
    if np.isfinite(row[0]) and row[0] > 0:
        half = 0.5 * row[0]
        found = False
        for k in range(5):
            if np.isfinite(row[k]) and np.isfinite(row[k+1]) and row[k] >= half >= row[k+1]:
                oz50[i] = z_o[k] + (row[k] - half) / max(row[k] - row[k+1], 1e-5) * (z_o[k+1] - z_o[k])
                found = True; break
        if not found and np.isfinite(row[5]) and row[5] > half:
            oz50[i] = 200.0
sdf["olm_soc_z50_cm"] = oz50
sdf.to_parquet(OUT / "stage10_olm_deep_soil_200cm.parquet", index=False)
print(f"Saved stage10_olm_deep_soil_200cm.parquet shape={sdf.shape} ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# PART 2: OpenLandMap Top 24 Global WRB 2020 1km Pedogenic Soil-Class Probabilities!
# ==============================================================================
print("\n=== [2/4] Streaming Top 24 Global WRB 2020 1km Pedogenic Probabilities (14 threads) ===", flush=True)
WRB_SPECS = [
    ("wrb_chernozem",  "sol/luvic.chernozems_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_phaeozem",   "sol/luvic.phaeozem_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_kastanozem", "sol/haplic.kastanozem_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_ferralsol",  "sol/geric.ferralsols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_acrisol",    "sol/ferric.acrisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_podzol",     "sol/albic.podzols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_luvisol",    "sol/albic.luvisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_cambisol",   "sol/luvic.cambisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_leptosol",   "sol/molic.leptosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_arenosol",   "sol/albic.arenosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_gleysol",    "sol/arenic.gleysols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_vertisol",   "sol/calcic.vertisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_regosol",    "sol/eutric.regosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_umbrisol",   "sol/alic.umbrisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_plinthosol", "sol/albic.plinthosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_solonetz",   "sol/albic.solonetz_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_calcisol",   "sol/luvic.calcisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_histosol",   "sol/folic.histosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_fluvisol",   "sol/eutric.fluvisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_alisol",     "sol/ferric.alisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_andosol",    "sol/mollic.andosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_nitisol",    "sol/mollic.nitisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_lixisol",    "sol/ferric.lixisols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
    ("wrb_planosol",   "sol/eutric.planosols_wrb2020_p_1km_s_1980_2020_go_epsg.4326_v20230411.tif", False, False),
]
wrb_res = {"profile_id": df["profile_id"].values}
with ThreadPoolExecutor(max_workers=6) as ex:
    for d_o in ex.map(fetch_olm, WRB_SPECS):
        wrb_res.update(d_o)
wdf = pd.DataFrame(wrb_res)
def ssum(cols):
    a = np.zeros(N, dtype=np.float32)
    for c in cols:
        if c in wdf.columns:
            a += np.nan_to_num(wdf[c].to_numpy(np.float32), nan=0.0)
    return a
wdf["wrb_sum_deep_mollic"]    = ssum(["wrb_chernozem", "wrb_phaeozem", "wrb_kastanozem", "wrb_umbrisol", "wrb_andosol"])
wdf["wrb_sum_deep_weathered"] = ssum(["wrb_ferralsol", "wrb_acrisol", "wrb_nitisol", "wrb_plinthosol", "wrb_alisol", "wrb_lixisol"])
wdf["wrb_sum_shallow_rock"]   = ssum(["wrb_leptosol", "wrb_regosol", "wrb_calcisol"])
wdf["wrb_sum_eluviated_E"]    = ssum(["wrb_podzol", "wrb_luvisol", "wrb_planosol"])
wdf["wrb_sum_hydric"]         = ssum(["wrb_gleysol", "wrb_histosol", "wrb_fluvisol"])
wdf.to_parquet(OUT / "stage10_wrb2020_probs.parquet", index=False)
print(f"Saved stage10_wrb2020_probs.parquet shape={wdf.shape} ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# PART 3: OpenLandMap MERIT-DEM Geomorphology (incl. CTI/PCurv/Convergence!) + Land-Use Change + Env
# ==============================================================================
print("\n=== [3/4] Streaming OpenLandMap MERIT Geomorphology + Land-Degradation + 1960-2015 Land-Use Change ===", flush=True)
ENV_SPECS = [
    ("olm_mrvbf_250m",        "layers250m/dtm_vbf_merit.dem_m_250m_s0..0cm_2017_v1.0.tif", False, True),
    ("olm_twi_500m",          "layers500m/dtm_twi_merit.dem_m_500m_s0..0cm_2017_v1.0.tif", False, True),
    ("olm_cti_250m",          "layers250m/dtm_cti_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, True),
    ("olm_pcurv_250m",        "layers250m/dtm_pcurv_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_convergence_250m",  "layers250m/dtm_convergence_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_slope_250m",        "layers250m/dtm_slope_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_rough_250m",        "layers250m/dtm_roughness_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_vrm_250m",          "layers250m/dtm_vrm_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_geom_250m",         "layers250m/dtm_geom_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", True, False),
    ("olm_devmag_250m",       "layers250m/dtm_dev-magnitude_merit.dem_m_250m_s0..0cm_2018_v1.0.tif", False, False),
    ("olm_bareearth_std",     "dtm/dtm.bareearth_ensemble_std_250m_s_2018_go_epsg4326_v20230221.tif", False, False),
    ("olm_degrad_sil_9km",    "layers250m/ldg_landscape.degradation_sil.9km_p_250m_s0..0cm_2000..2015_v1.0.tif", False, False),
    ("olm_ecotap_litho_250m", "layers250m/dtm_lithology_usgs.ecotapestry_c_250m_s0..0cm_2014_v1.0.tif", True, False),
    ("olm_ecotap_landf_250m", "layers250m/dtm_landform_usgs.ecotapestry_c_250m_s0..0cm_2014_v1.0.tif", True, False),
    ("olm_agb_esacci_100m",   "layers100m/lcv_biomass_esacci.agb.l4_mg.ha_100m_s0..0cm_2010_v2.02.tif", False, True),
    ("olm_s1_vh_100m",        "layers100m/lcv_vh_s1gbm.copernicus_m_100m_s0..0cm_2016..2017_epsg.4326_v1.0.tif", False, False),
    ("olm_glad_crop2000_100m","layers100m/cropland_glad.potapov.et.al_p_100m_s_20000101_20001231_go_epsg.4326_v20240624.tif", False, False),
    ("olm_fapar_ann_250m",    "layers250m/veg_fapar_proba.v.annual_d_250m_s0..0cm_2014..2017_v1.0.tif", False, True),
    ("olm_fapar_jan_250m",    "layers250m/veg_fapar_proba.v.jan_d_250m_s0..0cm_2014..2017_v1.0.tif", False, False),
    ("olm_fapar_jul_250m",    "layers250m/veg_fapar_proba.v.jul_d_250m_s0..0cm_2014..2017_v1.0.tif", False, False),
    ("olm_evi_level_250m",    "veg/veg_evi.mod13q1_stl.trend.logit.ols.alpha_m_250m_0..0cm_2000..2020_v0.2.tif", False, False),
    ("olm_pnv_biome_250m",    "predicted250m/pnv_biome.type_biome00k_c_250m_s0..0cm_2000..2017_v0.2.tif", True, False),
    ("olm_pnv_fapardiff_1km", "predicted1km/pnv_fapar_proba.v.annualdiff_d_1km_s0..0cm_2014..2017_v0.1.tif", False, False),
    ("olm_lst_jan_day",       "layers1km/clm_lst_mod11a2.jan.day_m_1km_s0..0cm_2000..2017_v1.0.tif", False, False),
    ("olm_lst_jul_day",       "layers1km/clm_lst_mod11a2.jul.day_m_1km_s0..0cm_2000..2017_v1.0.tif", False, False),
    ("olm_lst_jul_dn",        "layers1km/clm_lst_mod11a2.jul.daynight_m_1km_s0..0cm_2000..2017_v1.0.tif", False, False),
    ("olm_sm2rain_jan",       "layers1km/clm_precipitation_sm2rain.jan_m_1km_s0..0cm_2007..2018_v0.2.tif", False, False),
    ("olm_sm2rain_jul",       "layers1km/clm_precipitation_sm2rain.jul_m_1km_s0..0cm_2007..2018_v0.2.tif", False, False),
    ("olm_flo1k_mean_2000",   "layers1km/hyd_ann.streamflow_flo1k.mean_m_1km_s0..0cm_2000_v1.0.tif", False, False),
    ("olm_hilda_1960",        "layers1km/lcv_land.use.land.cover_hilda.plus_c_1km_0..0cm_1960_v1.0.tif", True, False),
    ("olm_hilda_2015",        "layers1km/lcv_land.use.land.cover_hilda.plus_c_1km_0..0cm_2015_v1.0.tif", True, False),
    ("olm_esacci_lc_1992",    "layers250m/lcv_land.cover_esacci.lc.l4_c_250m_s0..0cm_1992_v1.0.tif", True, False),
    ("olm_esacci_lc_2015",    "layers250m/lcv_land.cover_esacci.lc.l4_c_250m_s0..0cm_2015_v1.0.tif", True, False),
    ("olm_eq_dens_1km",       "layers1km/dtm_earthquakes.dens_earthquake.usgs_m_1km_s0..0cm_1910..2017_v1.0.tif", False, False),
    ("olm_nightlights_1km",   "layers1km/lcv_nightlights.stable_dmsp.pc2_m_1km_s0..0cm_1992..2013_v1.0.tif", False, False),
]
r_l250 = requests.get(f"{OLM_BASE}/?list-type=2&prefix=layers250m/&max-keys=150", timeout=15).text
all_l250 = [k for k in re.findall(r"<Key>([^<]+)</Key>", r_l250) if k.endswith(".tif")]
def fix_key(pat, fallback):
    ms = [k for k in all_l250 if re.search(pat, k)]
    return ms[-1] if ms else fallback

ENV_SPECS_FIXED = []
for cn, ky, ic, wc in ENV_SPECS:
    for c_chk, pat in [
        ("olm_degrad_sil_9km", r"ldg_landscape\.degradation"),
        ("olm_slope_250m",     r"dtm_slope_merit"),
        ("olm_rough_250m",     r"dtm_roughness_merit"),
        ("olm_vrm_250m",       r"dtm_vrm_merit"),
        ("olm_geom_250m",      r"dtm_geom_merit"),
        ("olm_devmag_250m",    r"dtm_dev-magnitude_merit"),
    ]:
        if cn == c_chk:
            ky = fix_key(pat, ky)
    ENV_SPECS_FIXED.append((cn, ky, ic, wc))

env_res = {"profile_id": df["profile_id"].values}
with ThreadPoolExecutor(max_workers=6) as ex:
    for d_o in ex.map(fetch_olm, ENV_SPECS_FIXED):
        env_res.update(d_o)
edf = pd.DataFrame(env_res)
if "olm_esacci_lc_1992" in edf.columns and "olm_esacci_lc_2015" in edf.columns:
    edf["lc_changed_1992_2015"] = (edf["olm_esacci_lc_1992"] != edf["olm_esacci_lc_2015"]).astype(np.float32)
if "olm_hilda_1960" in edf.columns and "olm_hilda_2015" in edf.columns:
    edf["hilda_changed_1960_2015"] = (edf["olm_hilda_1960"] != edf["olm_hilda_2015"]).astype(np.float32)
edf.to_parquet(OUT / "stage10_olm_env_all.parquet", index=False)
print(f"Saved stage10_olm_env_all.parquet shape={edf.shape} ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# PART 4: Join Concurrent Zenodo Hydrogeology Threads (wait up to 420s remaining!)
# ==============================================================================
print("\n=== [4/4] Finalizing Concurrent Zenodo Hydrogeology (Global 1km WTD + Aquifer) ===", flush=True)
for th in zen_threads:
    th.join(timeout=420.0)

hydro_res = {"profile_id": df["profile_id"].values}
if wtd_fp.exists() and wtd_fp.stat().st_size >= 28_000_000:
    try:
        with rasterio.open(wtd_fp) as src:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            arr[(arr < -50) | (arr > 5000)] = np.nan
            rr, cc = rasterio.transform.rowcol(src.transform, lons, lats)
            rr, cc = np.asarray(rr, dtype=np.int64), np.asarray(cc, dtype=np.int64)
            in_b = (rr >= 0) & (rr < src.height) & (cc >= 0) & (cc < src.width)
            rrc, ccc = np.clip(rr, 0, src.height - 1), np.clip(cc, 0, src.width - 1)
            pt, c01 = sample_arr(arr, rrc, ccc, win_r=2, is_cat=False, want_c01=True)
            pt[~in_b] = np.nan; c01[~in_b] = np.nan
            hydro_res["wtd_mean_m"] = pt
            hydro_res["wtd_mean_m_c01"] = c01
            wm = pt.astype(np.float64)
            hydro_res["wtd_log_m"] = np.log1p(np.maximum(wm, 0.0)).astype(np.float32)
            hydro_res["wtd_hydric_prob"] = np.exp(-np.maximum(wm, 0.0) / 2.0).astype(np.float32)
            hydro_res["wtd_loc_minus_c01"] = (wm - c01).astype(np.float32)
            print(f"  [OK] Global 1km WTD cov={np.isfinite(pt).mean()*100:.1f}% med={float(np.nanmedian(pt)):.2f}m", flush=True)
    except Exception as e:
        print(f"  [WARN] WTD sample: {e}", flush=True)
else:
    print("  [WARN] WTD did not finish within budget — continuing cleanly with Aquifer/OLM!", flush=True)

if aq_fp.exists() and aq_fp.stat().st_size >= 10_000_000:
    try:
        aq = pd.read_csv(aq_fp, low_memory=False)
        lat_c = [c for c in aq.columns if "lat" in c.lower()][0]
        lon_c = [c for c in aq.columns if "lon" in c.lower()][0]
        num_aq = [c for c in aq.columns if c not in (lat_c, lon_c) and pd.api.types.is_numeric_dtype(aq[c]) and any(k in c.lower() for k in ("poro", "perm", "k_", "trans", "stor", "thick", "hyd", "log"))]
        if not num_aq:
            num_aq = [c for c in aq.columns if c not in (lat_c, lon_c) and pd.api.types.is_numeric_dtype(aq[c])]
        aq_ok = aq[[lat_c, lon_c] + num_aq[:6]].dropna(subset=[lat_c, lon_c])
        la_a, lo_a = np.radians(aq_ok[lat_c].to_numpy(float)), np.radians(aq_ok[lon_c].to_numpy(float))
        xyz_a = np.column_stack([np.cos(la_a)*np.cos(lo_a), np.cos(la_a)*np.sin(lo_a), np.sin(la_a)])
        la_p, lo_p = np.radians(lats), np.radians(lons)
        xyz_p = np.column_stack([np.cos(la_p)*np.cos(lo_p), np.cos(la_p)*np.sin(lo_p), np.sin(la_p)])
        d_a, idx_a = cKDTree(xyz_a).query(xyz_p, k=1)
        km_a = 2.0 * 6371.0088 * np.arcsin(np.clip(d_a / 2.0, 0.0, 1.0))
        for c in num_aq[:6]:
            vals = aq_ok[c].to_numpy(np.float32)[idx_a]
            vals[km_a > 120.0] = np.nan
            hydro_res[f"aq_{c.lower()[:20]}"] = vals
        print(f"  [OK] Global Aquifer Properties +{min(6, len(num_aq))} cols ({num_aq[:6]}), cov={(km_a<=120).mean()*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  [WARN] Aquifer parse: {e}", flush=True)

pd.DataFrame(hydro_res).to_parquet(OUT / "stage10_hydro_wtd_aquifer.parquet", index=False)
print(f"\nDONE Step 2! Saved all 4 Earth-System tables in {time.time()-t0:.1f}s!", flush=True)
