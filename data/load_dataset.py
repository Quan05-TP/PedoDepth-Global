"""
PedoDepth-Global Unified Dataset Loader.

Reassembles the zstd-compressed split shards cleanly into the exact 72,921-profile
master table (or benchmark-only 41,630-profile subset) and optionally joins the
upgraded horizon-censoring sidecar and 100%-coverage native 90 m Copernicus DEM (GLO-90)
multi-scale catena features.

Usage:
    from data.load_dataset import load_pedodepth
    df, sidecar, tracks = load_pedodepth(include_extra=True, merge_glo90=True)
"""
from pathlib import Path
import json
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
BENCH_DIR = DATA_DIR / "benchmark"
SUPP_DIR = DATA_DIR / "supplement"
CONTRIB_DIR = DATA_DIR / "contributions"


def load_pedodepth(
    include_extra: bool = True,
    merge_glo90: bool = True,
    merge_sidecar: bool = False,
):
    """
    Loads PedoDepth-Global benchmark tables and feature-lineage metadata.

    Parameters
    ----------
    include_extra : bool, default True
        If True, appends `extra_wosis_26k.parquet` and `extra_kssl_5k.parquet`
        (all strictly >= 25.05 km from benchmark val/test) for 72,921 total rows.
        If False, returns only the 41,630 frozen benchmark profiles (train/val/test).
    merge_glo90 : bool, default True
        Left-joins the 18 native 90 m Copernicus DEM (GLO-90) metric terrain features
        (100.0% coverage across all 41,630 benchmark profiles across all 6 continents).
    merge_sidecar : bool, default False
        If True, joins horizon-censoring audit columns directly onto `df`.
        WARNING: Sidecar columns are strictly for training loss / offline evaluation ONLY
        and must NEVER be passed as model input features!

    Returns
    -------
    df : pd.DataFrame
    sidecar : pd.DataFrame
    tracks : dict
    """
    parts = [
        pd.read_parquet(BENCH_DIR / "bench_train.parquet"),
        pd.read_parquet(BENCH_DIR / "bench_val.parquet"),
        pd.read_parquet(BENCH_DIR / "bench_test.parquet"),
    ]
    if include_extra:
        parts.extend([
            pd.read_parquet(SUPP_DIR / "extra_wosis_26k.parquet"),
            pd.read_parquet(SUPP_DIR / "extra_kssl_5k.parquet"),
        ])

    df = pd.concat(parts, ignore_index=True)
    df["profile_id"] = df["profile_id"].astype(str)

    sidecar = pd.read_parquet(BENCH_DIR / "horizon_censoring_sidecar.parquet")
    sidecar["profile_id"] = sidecar["profile_id"].astype(str)
    sidecar = df[["profile_id"]].merge(sidecar, on="profile_id", how="left", validate="1:1")

    if merge_glo90:
        glo = pd.read_parquet(BENCH_DIR / "glo90_native_90m_bench.parquet")
        glo["profile_id"] = glo["profile_id"].astype(str)
        df = df.merge(glo, on="profile_id", how="left", validate="1:1")
        df["glo90_valid"] = df["glo90_valid"].fillna(0.0).astype("float32")

    if merge_sidecar:
        add_cols = [c for c in sidecar.columns if c not in df.columns]
        df = df.merge(sidecar[["profile_id"] + add_cols], on="profile_id", how="left", validate="1:1")

    tracks = json.loads((BENCH_DIR / "feature_lineage_and_tracks.json").read_text(encoding="utf-8"))
    return df, sidecar, tracks


if __name__ == "__main__":
    df, sc, tr = load_pedodepth(include_extra=True, merge_glo90=True)
    print(f"PedoDepth-Global loaded: {df.shape[0]:,} profiles x {df.shape[1]} columns")
    print("Splits:", df["split"].value_counts().to_dict())
    print("Tracks:", {k: len(v) for k, v in tr.items() if k.startswith("S11R2_")})
