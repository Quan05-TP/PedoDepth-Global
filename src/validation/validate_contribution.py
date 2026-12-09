"""
PedoDepth-Global Automated Collaborator Data Contribution Validator.

Validates any newly contributed CSV or Parquet soil-profile table under
`data/contributions/<YYYY>_<lab>_<region>/` for:
  1. Schema completeness & required columns (`profile_id, latitude, longitude` + >=1 of `A_cm, S_solum_cm`)
  2. Coordinate sanity (WGS84 bounds, no Null Island (0,0), duplicate IDs)
  3. Physical thickness & horizon-ordering sanity (0 < A <= 250, 0 < S <= 500, S >= A, max_pit >= S)
  4. Horizon boundary censoring status enum validation
  5. Exact float64 spherical clearance (>= 25.00 km) against frozen `bench_val` & `bench_test`
  6. Optional `metadata.yaml` schema verification

Usage:
    python src/validation/validate_contribution.py data/contributions/TEMPLATE_profiles.csv
    python src/validation/validate_contribution.py path/to/profiles.csv --metadata path/to/metadata.yaml
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_R = 6371.0088
REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_S_STATUS = {
    "confirmed_CR", "confirmed_continuous", "confirmed_interval",
    "right_censored", "capped_250", "buried_2Ab", "confirmed_buried", "unknown",
}
REQUIRED_META_KEYS = {"dataset_id", "title", "contributors", "license", "geographic_scope", "protocol"}


def to_unit_xyz(lat_deg, lon_deg):
    la = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lo = np.radians(np.asarray(lon_deg, dtype=np.float64))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def check_metadata(meta_path: Path):
    errors = []
    if not meta_path.exists():
        return [f"Metadata file not found: {meta_path}"]
    try:
        import yaml
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"Failed to parse YAML metadata {meta_path}: {e}"]
    if not isinstance(meta, dict):
        return [f"Metadata YAML must be a mapping, got {type(meta).__name__}"]
    missing = REQUIRED_META_KEYS - set(meta.keys())
    if missing:
        errors.append(f"Missing required metadata.yaml keys: {sorted(missing)}")
    return errors


def validate_profile_file(data_path: Path, meta_path: Path | None = None, strict_bench_clearance: bool = False):
    errors, warnings_list = [], []
    if not data_path.exists():
        print(f"[FAIL] Data file does not exist: {data_path}")
        return 1

    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix.lower() in (".csv", ".tsv"):
        df = pd.read_csv(data_path, sep="\t" if data_path.suffix.lower() == ".tsv" else ",")
    else:
        print(f"[FAIL] Unsupported file format {data_path.suffix}. Use .csv, .tsv, or .parquet.")
        return 1

    n = len(df)
    if n == 0:
        errors.append("Dataset contains 0 rows.")

    # 1) Required columns
    for col in ("profile_id", "latitude", "longitude"):
        if col not in df.columns:
            errors.append(f"Missing required column: `{col}`")
    has_a = "A_cm" in df.columns
    has_s = "S_solum_cm" in df.columns
    if not (has_a or has_s):
        errors.append("Dataset must include at least one target column: `A_cm` or `S_solum_cm`.")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1

    # 2) ID uniqueness & coordinate bounds
    pids = df["profile_id"].astype(str)
    n_dup_id = int(pids.duplicated().sum())
    if n_dup_id > 0:
        errors.append(f"Found {n_dup_id} duplicate `profile_id` values.")

    lat = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(np.float64)
    lon = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(np.float64)
    bad_coord = (~np.isfinite(lat)) | (~np.isfinite(lon)) | (lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)
    if bad_coord.any():
        errors.append(f"Found {int(bad_coord.sum())} rows with invalid/missing WGS84 coordinates.")
    null_island = (np.abs(lat) < 1e-4) & (np.abs(lon) < 1e-4)
    if null_island.any():
        warnings_list.append(f"Found {int(null_island.sum())} rows near Null Island (0, 0) — please verify.")

    # 3) Target bounds & S >= A physical ordering
    a_val = pd.to_numeric(df["A_cm"], errors="coerce").to_numpy(np.float64) if has_a else np.full(n, np.nan)
    s_val = pd.to_numeric(df["S_solum_cm"], errors="coerce").to_numpy(np.float64) if has_s else np.full(n, np.nan)

    if has_a:
        fin_a = np.isfinite(a_val)
        bad_a = fin_a & ((a_val <= 0) | (a_val > 250))
        if bad_a.any():
            errors.append(f"Found {int(bad_a.sum())} rows with `A_cm` outside (0, 250] cm.")
    if has_s:
        fin_s = np.isfinite(s_val)
        bad_s = fin_s & ((s_val <= 0) | (s_val > 500))
        if bad_s.any():
            errors.append(f"Found {int(bad_s.sum())} rows with `S_solum_cm` outside (0, 500] cm.")
    if has_a and has_s:
        both = np.isfinite(a_val) & np.isfinite(s_val)
        viol_sa = both & (s_val + 1e-6 < a_val)
        if viol_sa.any():
            errors.append(f"Physical ordering violation: {int(viol_sa.sum())} rows have `S_solum_cm < A_cm`.")

    if "max_pit_depth_cm" in df.columns and has_s:
        pit = pd.to_numeric(df["max_pit_depth_cm"], errors="coerce").to_numpy(np.float64)
        viol_pit = np.isfinite(pit) & np.isfinite(s_val) & (pit + 1e-6 < s_val)
        if viol_pit.any():
            warnings_list.append(f"{int(viol_pit.sum())} rows have `max_pit_depth_cm < S_solum_cm`.")

    # 4) Censoring status enum
    status_summary = {}
    if "S_boundary_status" in df.columns:
        st = df["S_boundary_status"].fillna("unknown").astype(str).str.strip()
        illegal_st = sorted(set(st.unique()) - VALID_S_STATUS)
        if illegal_st:
            errors.append(f"Illegal `S_boundary_status` values: {illegal_st}. Allowed: {sorted(VALID_S_STATUS)}")
        status_summary = (st.value_counts(normalize=True) * 100).round(1).to_dict()
    else:
        warnings_list.append("Column `S_boundary_status` not provided (strongly recommended to distinguish confirmed_CR vs right_censored!).")

    # 5) Exact float64 spherical spatial clearance against frozen benchmark val & test!
    vt_paths = [REPO_ROOT / "data/benchmark/bench_val.parquet", REPO_ROOT / "data/benchmark/bench_test.parquet"]
    clearance_info = "benchmark val/test parquet not found locally (skipped)"
    if all(p.exists() for p in vt_paths) and (~bad_coord).any():
        vt_df = pd.concat([pd.read_parquet(p, columns=["latitude", "longitude"]) for p in vt_paths], ignore_index=True)
        vt_xyz = to_unit_xyz(vt_df["latitude"], vt_df["longitude"])
        c_xyz = to_unit_xyz(lat[~bad_coord], lon[~bad_coord])
        d_ch, _ = cKDTree(vt_xyz).query(c_xyz, k=1)
        d_km = 2.0 * EARTH_R * np.arcsin(np.clip(d_ch / 2.0, 0.0, 1.0))
        n_far = int((d_km >= 25.0).sum())
        n_near = int((d_km < 25.0).sum())
        clearance_info = (
            f"min_dist_to_valtest={float(np.min(d_km)):.2f} km | "
            f">=25.00 km (train-eligible): {n_far:,}/{len(d_km):,} ({n_far/len(d_km)*100:.1f}%) | "
            f"<25.00 km (auto-buffered from bench training): {n_near:,}"
        )
        if strict_bench_clearance and n_near > 0:
            errors.append(f"Strict clearance enabled: {n_near} contributed rows lie < 25.00 km from frozen val/test.")

    # 6) Metadata check
    if meta_path is not None:
        errors.extend(check_metadata(meta_path))

    # Print structured Markdown validation summary
    print(f"### PedoDepth-Global Contribution Validation Report: `{data_path.name}`")
    print(f"- **Profiles**: `{n:,}` | **Valid A_cm**: `{int(np.isfinite(a_val).sum()):,}` | **Valid S_solum_cm**: `{int(np.isfinite(s_val).sum()):,}`")
    if np.isfinite(a_val).any():
        print(f"- **A_cm stats**: mean=`{np.nanmean(a_val):.1f} cm`, median=`{np.nanmedian(a_val):.1f} cm`")
    if np.isfinite(s_val).any():
        print(f"- **S_solum_cm stats**: mean=`{np.nanmean(s_val):.1f} cm`, median=`{np.nanmedian(s_val):.1f} cm`")
    if status_summary:
        print(f"- **Boundary status (%)**: `{status_summary}`")
    print(f"- **Spatial clearance vs frozen Val/Test**: {clearance_info}")
    for w in warnings_list:
        print(f"- [WARN] {w}")
    for e in errors:
        print(f"- [FAIL] {e}")

    if errors:
        print("\nRESULT: FAILED")
        return 1
    print("\nRESULT: PASSED")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Validate a PedoDepth-Global collaborator soil dataset.")
    ap.add_argument("data_file", type=Path, help="Path to contributed profiles.csv or profiles.parquet")
    ap.add_argument("--metadata", type=Path, default=None, help="Optional path to metadata.yaml")
    ap.add_argument("--strict-25km", action="store_true", help="Fail if any row lies <25.00 km from frozen val/test")
    args = ap.parse_args()
    sys.exit(validate_profile_file(args.data_file, args.metadata, strict_bench_clearance=args.strict_25km))


if __name__ == "__main__":
    main()
