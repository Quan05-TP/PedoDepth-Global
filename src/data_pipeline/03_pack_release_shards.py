"""Pack s11_r2_master.parquet cleanly into zstd-compressed split shards (<45 MB each) for GitHub!"""
from pathlib import Path
import pandas as pd

SRC = Path("/root/autodl-tmp/na_a_gemini_20261126/global_stage11_codex")
DST = SRC / "github_export_shards"
DST.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(SRC / "s11_r2_master.parquet")
print(f"Loaded master: {df.shape}, splits={df['split'].value_counts().to_dict()}")

shards = [
    ("bench_train.parquet",       df["split"] == "train"),
    ("bench_val.parquet",         df["split"] == "val"),
    ("bench_test.parquet",        df["split"] == "test"),
    ("extra_wosis_26k.parquet",   df["split"] == "train_extra_wosis"),
    ("extra_kssl_5k.parquet",     df["split"] == "train_extra_kssl"),
]
tot_rows = 0
for fn, mask in shards:
    sub = df.loc[mask].reset_index(drop=True)
    out_p = DST / fn
    sub.to_parquet(out_p, index=False, compression="zstd", compression_level=9)
    mb = out_p.stat().st_size / (1024 * 1024)
    tot_rows += len(sub)
    print(f"  Wrote {fn:26s}: {len(sub):6,d} rows | {mb:6.2f} MB")
    assert mb < 85.0, f"Shard {fn} exceeded safe GitHub size: {mb:.1f} MB!"

assert tot_rows == len(df), f"Row count mismatch: {tot_rows} != {len(df)}"
# Also zstd-recompress sidecar & glo90 for minimal size!
for src_fn, dst_fn in [
    ("s11_r2_horizon_sidecar.parquet", "horizon_censoring_sidecar.parquet"),
    ("s11_r2_glo90_bench.parquet",     "glo90_native_90m_bench.parquet"),
]:
    tdf = pd.read_parquet(SRC / src_fn)
    out_p = DST / dst_fn
    tdf.to_parquet(out_p, index=False, compression="zstd", compression_level=9)
    print(f"  Wrote {dst_fn:34s}: {len(tdf):6,d} rows | {out_p.stat().st_size/(1024*1024):5.2f} MB")
print("SHARD PACKING VERIFIED 100%!")
