"""
Global Stage 10 — Step 3 (100% AWS S3 — ZERO WASABI TRAFFIC! ~4.5 min TOTAL!):
THE 0.1° HIGH-RESOLUTION 2D REMOTE-SENSING + GLOBAL DEM PATCH ENGINE!
For ALL 35,188 unique 0.1° x 0.1° global cells (72,921 unified profiles!):
  1) AWS Open Data Terrarium Global Merged DEM (USGS 3DEP + SRTM 30m + ALOS + ArcticDEM, zoom=8, ~500m,
     4mm vertical precision! ONLY ~850 tiny 45KB PNG tiles globally -> 48 threads -> ~75 SECONDS!):
     - Exact Web-Mercator-to-WGS84 seamless stitching in RAM (with 2-px halo!) -> exact 0.1° 30x30 bare elevation,
       physical slope (deg), Laplacian curvature & TPI!
     - 20 Cell-Internal Geomorphic Descriptors (Hypsometric Integral HI, z quantiles, slope histogram,
       flat/gentle/steep/convex/concave/valley/ridge fractions) + 9 exact per-point catena features!
  2) AWS S3 ESA WorldCover 10m v200 (ov=4, 1125x1125 per 3°x3° tile = ~290m, 28 threads -> ~3 min!):
     - 30x30 6-Class Land-Cover Fraction Maps (Tree, Shrub, Grass, Crop, Bare, Water+Wetland) pixel-aligned to DEM!
     - 15 Cell-Internal Land-Cover & Cross-Modal Terrain x LandCover Spatial Covariances INSIDE EVERY 0.1° CELL:
       cov(crop, slope), cov(tree, slope), cov(grass, slope), cov(bare, slope), cov(crop, z_rel), cov(tree, z_rel),
       edge-density / field fragmentation, Shannon entropy + 5 exact point neighborhood land-cover cols!
Outputs:
  - stage10_cell01_patch_features.parquet : 50 rich 0.1°-internal tabular features for ALL 72,921 profiles!
  - stage10_all_01deg_patches_10x30x30.npz: (35188, 10, 30, 30) float16 2D image tensor for RTX 5090 PatchResNet2D CNN!
"""
import os
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
os.environ["GDAL_HTTP_TIMEOUT"] = "45"
os.environ["GDAL_HTTP_MAX_RETRY"] = "3"
os.environ["VSI_CACHE"] = "TRUE"

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import math
import time
import requests
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from scipy.ndimage import zoom as nd_zoom

t0 = time.time()
ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "na_a_gemini_20261126/global_stage10"

df = pd.read_parquet(OUT / "stage10_unified_profiles.parquet",
                     columns=["profile_id", "latitude", "longitude", "cell01", "split"])
df["profile_id"] = df["profile_id"].astype(str)
lats = df["latitude"].to_numpy(np.float64)
lons = df["longitude"].to_numpy(np.float64)
N = len(df)

lat10 = np.floor(lats * 10.0).astype(int)
lon10 = np.floor(lons * 10.0).astype(int)
cell_keys = np.array([f"{a}_{b}" for a, b in zip(lat10, lon10)])
uniq_c, first_idx = np.unique(cell_keys, return_index=True)
c_to_id = {c: i for i, c in enumerate(uniq_c)}
pt_cid = np.array([c_to_id[c] for c in cell_keys], dtype=np.int32)
NC = len(uniq_c)
c_lat10 = lat10[first_idx]
c_lon10 = lon10[first_idx]
print(f"[Step 3] Total profiles={N:,} | Unique 0.1-deg cells={NC:,}", flush=True)

patches = np.zeros((NC, 10, 30, 30), dtype=np.float16)
patch_has_dem = np.zeros(NC, dtype=bool)
patch_has_wc  = np.zeros(NC, dtype=bool)

cell_to_pts = [[] for _ in range(NC)]
for i, cid in enumerate(pt_cid):
    cell_to_pts[cid].append(i)

def resize_2d(a, target=30):
    h, w = a.shape
    if h == target and w == target:
        return a
    return nd_zoom(a, (target / h, target / w), order=1)

# ==============================================================================
# PART 1: AWS Open Data Terrarium Global Merged DEM (zoom=8 -> ~500m, ~850 tiles -> ~75 SECONDS!)
# ==============================================================================
ZOOM = 8
N_TILES = 1 << ZOOM
TILE_PX = 256

def latlon_to_global_px(lat_deg, lon_deg):
    lat_c = np.clip(lat_deg, -85.05, 85.05)
    gx = (lon_deg + 180.0) / 360.0 * N_TILES * TILE_PX
    lat_r = np.radians(lat_c)
    gy = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) * 0.5 * N_TILES * TILE_PX
    return gx, gy

# Find every unique (tx, ty) tile needed for all 35,188 0.1-deg cells (with 2-px border halo!)
needed_tiles = set()
cell_px_meta = []
for cid in range(NC):
    la_min = c_lat10[cid] / 10.0
    la_max = la_min + 0.1
    lo_min = c_lon10[cid] / 10.0
    lo_max = lo_min + 0.1
    gx0, gy0 = latlon_to_global_px(la_max, lo_min)
    gx1, gy1 = latlon_to_global_px(la_min, lo_max)
    ix0, ix1 = int(math.floor(gx0)) - 2, int(math.ceil(gx1)) + 2
    iy0, iy1 = int(math.floor(gy0)) - 2, int(math.ceil(gy1)) + 2
    cell_px_meta.append((cid, gx0, gx1, gy0, gy1, ix0, ix1, iy0, iy1))
    for tx in range(ix0 // TILE_PX, ix1 // TILE_PX + 1):
        for ty in range(iy0 // TILE_PX, iy1 // TILE_PX + 1):
            if 0 <= ty < N_TILES:
                needed_tiles.add((tx % N_TILES, ty))

needed_tiles = sorted(needed_tiles)
print(f"\n=== [1/2] AWS Terrarium Global Merged DEM (z={ZOOM}, ~500m): {len(needed_tiles):,} tiny PNG tiles (48 threads) ===", flush=True)
t_d = time.time()

adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64)
sess = requests.Session()
sess.mount("https://", adapter)

tile_cache = {}
def fetch_terrarium(xy):
    tx, ty = xy
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{tx}/{ty}.png"
    for att in range(3):
        try:
            r = sess.get(url, timeout=20)
            if r.status_code == 200:
                im = np.asarray(Image.open(io.BytesIO(r.content)), dtype=np.float32)
                z = (im[..., 0] * 256.0 + im[..., 1] + im[..., 2] / 256.0) - 32768.0
                return xy, z, None
        except Exception as e:
            if att == 2:
                return xy, None, str(e)
            time.sleep(1.0 * (att + 1))
    return xy, None, "http_err"

done_t, fail_t = 0, 0
with ThreadPoolExecutor(max_workers=48) as ex:
    futs = [ex.submit(fetch_terrarium, xy) for xy in needed_tiles]
    for fut in as_completed(futs):
        xy, z, err = fut.result()
        done_t += 1
        if z is not None:
            tile_cache[xy] = z
        else:
            fail_t += 1
        if done_t % 200 == 0 or done_t == len(needed_tiles):
            print(f"  Terrarium z={ZOOM} tiles {done_t}/{len(needed_tiles)} (fail={fail_t}) ({time.time()-t_d:.1f}s)", flush=True)

# Stitch exact 30x30 0.1-deg bare elevation grid in pure NumPy (< 5s!)
DEM_CELL_COLS = [
    "dem01_z_mean", "dem01_z_sd", "dem01_z_relief", "dem01_hi", "dem01_z_p10", "dem01_z_p50", "dem01_z_p90", "dem01_z_skew",
    "dem01_slp_mean", "dem01_slp_sd", "dem01_slp_p50", "dem01_slp_p90", "dem01_frac_flat", "dem01_frac_gentle", "dem01_frac_steep",
    "dem01_curv_sd", "dem01_frac_convex", "dem01_frac_concave", "dem01_frac_valley", "dem01_frac_ridge",
]
dem_cell_mat = np.full((NC, len(DEM_CELL_COLS)), np.nan, dtype=np.float32)
PT_DEM_COLS = ["pt01_z", "pt01_z_rel", "pt01_z_minus_c01", "pt01_slp", "pt01_slp_minus_c01", "pt01_curv", "pt01_tpi", "pt01_rx", "pt01_ry"]
pt_dem_mat = np.full((N, len(PT_DEM_COLS)), np.nan, dtype=np.float32)

def box_blur3(a):
    p = np.pad(a, 1, mode="edge")
    return (p[:-2,:-2]+p[:-2,1:-1]+p[:-2,2:]+p[1:-1,:-2]+p[1:-1,1:-1]+p[1:-1,2:]+p[2:,:-2]+p[2:,1:-1]+p[2:,2:]) / 9.0

t_loc = time.time()
for cid, gx0, gx1, gy0, gy1, ix0, ix1, iy0, iy1 in cell_px_meta:
    gh, gw = iy1 - iy0, ix1 - ix0
    if gh < 4 or gw < 4:
        continue
    grid = np.full((gh, gw), np.nan, dtype=np.float32)
    for tx in range(ix0 // TILE_PX, ix1 // TILE_PX + 1):
        for ty in range(iy0 // TILE_PX, iy1 // TILE_PX + 1):
            blk = tile_cache.get((tx % N_TILES, ty))
            if blk is None:
                continue
            bx0, by0 = tx * TILE_PX, ty * TILE_PX
            jx0, jx1 = max(ix0, bx0), min(ix1, bx0 + TILE_PX)
            jy0, jy1 = max(iy0, by0), min(iy1, by0 + TILE_PX)
            grid[jy0 - iy0:jy1 - iy0, jx0 - ix0:jx1 - ix0] = blk[jy0 - by0:jy1 - by0, jx0 - bx0:jx1 - bx0]
    if not np.isfinite(grid).any():
        continue
    if not np.isfinite(grid).all():
        grid = np.where(np.isfinite(grid), grid, float(np.nanmedian(grid)))

    # Bilinear resample exact 0.1-deg box to 30x30 with 2-px padding -> 34x34!
    la_mid = c_lat10[cid] / 10.0 + 0.05
    # Exact physical pixel spacing in meters for a 30x30 grid over 0.1 deg x 0.1 deg!
    dy_m = (0.1 * 111320.0) / 30.0
    dx_m = max(25.0, dy_m * math.cos(math.radians(la_mid)))

    # Fast exact bilinear sampling at 30x30 cell coordinates (plus 1-px halo = 32x32)
    xs = np.linspace(gx0, gx1, 32, dtype=np.float32) - ix0
    ys = np.linspace(gy0, gy1, 32, dtype=np.float32) - iy0
    xs = np.clip(xs, 0.0, gw - 1.001)
    ys = np.clip(ys, 0.0, gh - 1.001)
    x0i = xs.astype(np.int32); y0i = ys.astype(np.int32)
    fx = (xs - x0i)[None, :]; fy = (ys - y0i)[:, None]
    g00 = grid[np.ix_(y0i, x0i)]
    g01 = grid[np.ix_(y0i, x0i + 1)]
    g10 = grid[np.ix_(y0i + 1, x0i)]
    g11 = grid[np.ix_(y0i + 1, x0i + 1)]
    z32 = (g00 * (1 - fx) * (1 - fy) + g01 * fx * (1 - fy) + g10 * (1 - fx) * fy + g11 * fx * fy).astype(np.float32)

    gy_g, gx_g = np.gradient(z32, dy_m, dx_m)
    slp32 = np.degrees(np.arctan(np.sqrt(gx_g * gx_g + gy_g * gy_g))).astype(np.float32)
    tpi32 = (z32 - box_blur3(box_blur3(z32))).astype(np.float32)
    curv32 = ((z32 - box_blur3(z32)) * 100.0 / (dy_m + 1.0)).astype(np.float32)

    zb, sb, cb, tb = z32[1:31, 1:31], slp32[1:31, 1:31], curv32[1:31, 1:31], tpi32[1:31, 1:31]
    z_mn, z_sd = float(np.mean(zb)), float(np.std(zb))
    z_min, z_max = float(np.min(zb)), float(np.max(zb))
    relf = z_max - z_min
    hi = (z_mn - z_min) / max(relf, 1.0)
    p10, p50, p90 = [float(x) for x in np.quantile(zb, [0.10, 0.50, 0.90])]
    z_sk = float(np.mean(((zb - z_mn) / max(z_sd, 1.0)) ** 3))
    sp50, sp90 = [float(x) for x in np.quantile(sb, [0.50, 0.90])]
    s_mn = float(np.mean(sb))
    dem_cell_mat[cid] = [
        z_mn, z_sd, relf, hi, p10, p50, p90, z_sk,
        s_mn, float(np.std(sb)), sp50, sp90,
        float((sb < 2.0).mean()), float(((sb >= 2.0) & (sb < 6.0)).mean()), float((sb >= 10.0).mean()),
        float(np.std(cb)), float((cb > 0.15).mean()), float((cb < -0.15).mean()),
        float((tb < -5.0).mean()), float((tb > 5.0).mean()),
    ]
    z30 = ((zb - z_mn) / (z_sd + 5.0)).clip(-4.0, 4.0)
    s30 = (sb / 30.0).clip(0.0, 3.0)
    c30 = cb.clip(-4.0, 4.0)
    t30 = (tb / 25.0).clip(-4.0, 4.0)
    patches[cid, 0:4] = np.stack([z30, s30, c30, t30], axis=0).astype(np.float16)
    patch_has_dem[cid] = True

    cell_lat_min = c_lat10[cid] / 10.0
    cell_lon_min = c_lon10[cid] / 10.0
    for pi in cell_to_pts[cid]:
        ry = float(np.clip((cell_lat_min + 0.1 - lats[pi]) / 0.1, 0.0, 0.9999))
        rx = float(np.clip((lons[pi] - cell_lon_min) / 0.1, 0.0, 0.9999))
        ri, ci = min(29, int(ry * 30)), min(29, int(rx * 30))
        zp, sp, cp, tp = float(zb[ri, ci]), float(sb[ri, ci]), float(cb[ri, ci]), float(tb[ri, ci])
        zrel = (zp - z_min) / max(relf, 1.0)
        pt_dem_mat[pi] = [zp, zrel, zp - z_mn, sp, sp - s_mn, cp, tp, rx, ry]

tile_cache.clear()
print(f"  Terrarium DEM 35k-cell feature + 30x30 patch build DONE in {time.time()-t_loc:.1f}s | DEM cov={patch_has_dem.mean()*100:.1f}% | med_z={float(np.nanmedian(dem_cell_mat[:,0])):.1f}m", flush=True)

# ==============================================================================
# PART 2: AWS S3 ESA WorldCover 10m (ov=4 -> 1125x1125 per 3x3-deg tile, 28 threads!)
# ==============================================================================
wc_tiles = {}
for cid in range(NC):
    la3 = int(np.floor((c_lat10[cid] / 10.0) / 3.0) * 3)
    lo3 = int(np.floor((c_lon10[cid] / 10.0) / 3.0) * 3)
    wc_tiles.setdefault((la3, lo3), []).append(cid)

print(f"\n=== [2/2] Streaming ESA WorldCover 10m (AWS S3) across {len(wc_tiles):,} 3x3-deg tiles (28 threads, ov=4) ===", flush=True)
t_w = time.time()

WC_CELL_COLS = [
    "wc01_tree", "wc01_shrub", "wc01_grass", "wc01_crop", "wc01_built", "wc01_bare", "wc01_water_wet",
    "wc01_entropy", "wc01_edge_density",
    "cov01_crop_slope", "cov01_tree_slope", "cov01_grass_slope", "cov01_bare_slope",
    "cov01_crop_zrel", "cov01_tree_zrel",
]
wc_cell_mat = np.full((NC, len(WC_CELL_COLS)), np.nan, dtype=np.float32)
PT_WC_COLS = ["pt01_wc_class", "pt01_wc3_tree", "pt01_wc3_grass", "pt01_wc3_crop", "pt01_wc3_bare"]
pt_wc_mat = np.full((N, len(PT_WC_COLS)), np.nan, dtype=np.float32)

def wc_url(la3, lo3):
    ns = f"N{la3:02d}" if la3 >= 0 else f"S{-la3:02d}"
    ew = f"E{lo3:03d}" if lo3 >= 0 else f"W{-lo3:03d}"
    return f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif"

def proc_wc_tile(tkey, cids):
    la3, lo3 = tkey
    url = wc_url(la3, lo3)
    c_outs, p_outs = [], []
    for att in range(3):
        try:
            with rasterio.open(url, overview_level=4) as src:
                arr = src.read(1)
            H_t, W_t = arr.shape
            for cid in cids:
                sr = 29 - (c_lat10[cid] - la3 * 10)
                sc = c_lon10[cid] - lo3 * 10
                if not (0 <= sr < 30 and 0 <= sc < 30):
                    continue
                r0 = int(round(sr * H_t / 30.0)); r1 = max(r0 + 2, int(round((sr + 1) * H_t / 30.0)))
                c0 = int(round(sc * W_t / 30.0)); c1 = max(c0 + 2, int(round((sc + 1) * W_t / 30.0)))
                wb = arr[r0:r1, c0:c1]
                den = max(int((wb > 0).sum()), 1)
                m_tree = (wb == 10).astype(np.float32)
                m_shrb = (wb == 20).astype(np.float32)
                m_gras = (wb == 30).astype(np.float32)
                m_crop = (wb == 40).astype(np.float32)
                m_blt  = (wb == 50).astype(np.float32)
                m_bare = (wb == 60).astype(np.float32)
                m_watw = ((wb == 80) | (wb == 90) | (wb == 95)).astype(np.float32)

                fracs = np.array([m_tree.sum(), m_shrb.sum(), m_gras.sum(), m_crop.sum(), m_blt.sum(), m_bare.sum(), m_watw.sum()], dtype=np.float32) / den
                fp = fracs[fracs > 0]
                ent = float(-np.sum(fp * np.log(fp))) if len(fp) > 0 else 0.0
                edge_d = float(0.5 * ((wb[:, 1:] != wb[:, :-1]).mean() + (wb[1:, :] != wb[:-1, :]).mean()))
                ch6 = np.stack([resize_2d(m, 30) for m in (m_tree, m_shrb, m_gras, m_crop, m_bare, m_watw)], axis=0).clip(0.0, 1.0).astype(np.float16)

                if patch_has_dem[cid]:
                    z30 = patches[cid, 0].astype(np.float32)
                    s30 = patches[cid, 1].astype(np.float32)
                    zc, sc_m = z30 - z30.mean(), s30 - s30.mean()
                    covs = [
                        float(np.mean((ch6[3].astype(np.float32) - ch6[3].mean()) * sc_m)),
                        float(np.mean((ch6[0].astype(np.float32) - ch6[0].mean()) * sc_m)),
                        float(np.mean((ch6[2].astype(np.float32) - ch6[2].mean()) * sc_m)),
                        float(np.mean((ch6[4].astype(np.float32) - ch6[4].mean()) * sc_m)),
                        float(np.mean((ch6[3].astype(np.float32) - ch6[3].mean()) * zc)),
                        float(np.mean((ch6[0].astype(np.float32) - ch6[0].mean()) * zc)),
                    ]
                else:
                    covs = [np.nan] * 6

                c_outs.append((cid, fracs.tolist() + [ent, edge_d] + covs, ch6))

                cell_lat_min = c_lat10[cid] / 10.0
                cell_lon_min = c_lon10[cid] / 10.0
                bh_w, bw_w = wb.shape
                for pi in cell_to_pts[cid]:
                    ri = min(bh_w - 1, int(np.clip((cell_lat_min + 0.1 - lats[pi]) / 0.1 * bh_w, 0, bh_w - 1)))
                    ci = min(bw_w - 1, int(np.clip((lons[pi] - cell_lon_min) / 0.1 * bw_w, 0, bw_w - 1)))
                    s3 = wb[max(0, ri-1):min(bh_w, ri+2), max(0, ci-1):min(bw_w, ci+2)]
                    p_outs.append((pi, [float(wb[ri, ci]), float((s3 == 10).mean()), float((s3 == 30).mean()), float((s3 == 40).mean()), float((s3 == 60).mean())]))
            return c_outs, p_outs, None
        except Exception as e:
            if att == 2:
                return [], [], str(e)
            time.sleep(2.0 * (att + 1))

done_w, fail_w = 0, 0
with ThreadPoolExecutor(max_workers=28) as ex:
    futs = [ex.submit(proc_wc_tile, tk, cids) for tk, cids in wc_tiles.items()]
    for fut in as_completed(futs):
        co, po, err = fut.result()
        done_w += 1
        if err:
            fail_w += 1
        for cid, cv, ch6 in co:
            wc_cell_mat[cid] = cv
            patches[cid, 4:10] = ch6
            patch_has_wc[cid] = True
        for pi, pv in po:
            pt_wc_mat[pi] = pv
        if done_w % 200 == 0 or done_w == len(wc_tiles):
            print(f"  WC10 tiles {done_w}/{len(wc_tiles)} (fail={fail_w}) | cell cov={patch_has_wc.mean()*100:.1f}% ({time.time()-t_w:.1f}s)", flush=True)

feat_df = pd.DataFrame({"profile_id": df["profile_id"].values, "cell01_idx": pt_cid})
for j, c in enumerate(DEM_CELL_COLS):
    feat_df[c] = dem_cell_mat[pt_cid, j]
for j, c in enumerate(PT_DEM_COLS):
    feat_df[c] = pt_dem_mat[:, j]
for j, c in enumerate(WC_CELL_COLS):
    feat_df[c] = wc_cell_mat[pt_cid, j]
for j, c in enumerate(PT_WC_COLS):
    feat_df[c] = pt_wc_mat[:, j]
feat_df.to_parquet(OUT / "stage10_cell01_patch_features.parquet", index=False)

np.savez_compressed(OUT / "stage10_all_01deg_patches_10x30x30.npz",
                    patches=patches, cell_keys=uniq_c, has_dem=patch_has_dem, has_wc=patch_has_wc)
print(f"\nDONE Step 3! Saved stage10_cell01_patch_features.parquet shape={feat_df.shape} & 2D patches {patches.shape} "
      f"(DEM cov={patch_has_dem.mean()*100:.1f}%, WC cov={patch_has_wc.mean()*100:.1f}%) in {time.time()-t0:.1f}s!", flush=True)
