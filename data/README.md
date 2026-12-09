# PedoDepth-Global Data Directory

All benchmark datasets are stored as `zstd`-compressed Apache Parquet shards (`< 45 MB` each—no Git LFS required) and reassemble cleanly into the exact **72,921-profile** global master table via `data/load_dataset.py`.

## Quickstart

```python
from data.load_dataset import load_pedodepth

# Full unified dataset (41,630 frozen benchmark + 31,291 certified >=25.05 km extra profiles)
df, sidecar, tracks = load_pedodepth(include_extra=True, merge_glo90=True)

print(df.shape)                      # (72921, 966)
print(df["split"].value_counts())    # train, val, test, train_extra_wosis, train_extra_kssl

# Pure Clean certified feature list (859 features; zero Stage-9 OOF, zero quarantined rasters)
clean_features = tracks["S11R2_Full_Clean"]
```

## Subfolders

- [`benchmark/`](benchmark/) — Immutable frozen splits (`bench_train`, `bench_val`, `bench_test`), the horizon-censoring audit sidecar, 100%-coverage native 90 m `GLO-90` terrain features, and `feature_lineage_and_tracks.json`.
- [`supplement/`](supplement/) — Certified `>= 25.05 km` spatially buffered supplemental WoSIS (`26,254`) and KSSL (`5,037`) training profiles.
- [`nested_caches/`](nested_caches/) — Strictly nested out-of-fold auxiliary caches (GBDT teacher, 2D `0.1°` patch CNN, symbolic regression physical residuals).
- [`contributions/`](contributions/) — Collaborator data upload dropzone with ready-to-use CSV/YAML templates and instructions. See [`contributions/README.md`](contributions/README.md) and [`../CONTRIBUTING.md`](../CONTRIBUTING.md).

For complete column-level documentation, see [`../DATA_DICTIONARY.md`](../DATA_DICTIONARY.md).
