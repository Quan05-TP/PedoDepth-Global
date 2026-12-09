## Collaborator Soil Profile Data Contribution

### 1. Dataset Summary
- **Folder Path**: `data/contributions/<YYYY>_<lab_or_author>_<region>/`
- **Region / Countries**:
- **Number of Profiles**:
- **Targets Included**: [ ] `A_cm`  [ ] `S_solum_cm`  [ ] `S_boundary_status`  [ ] `max_pit_depth_cm`
- **Intended Role**: [ ] Training Supplement (`>=25 km` buffered from benchmark val/test)  [ ] External Blind Test Set
- **License**: (e.g. `CC-BY-4.0` / `CC0-1.0`)

### 2. Data Quality & Zero-Leakage Checklist
- [ ] `metadata.yaml` filled out with citation, protocol, and censoring policy
- [ ] Coordinates are WGS84 (`EPSG:4326`) with verified decimal precision
- [ ] Horizon ordering verified (`S_solum_cm >= A_cm` and `max_pit_depth_cm >= S_solum_cm`)
- [ ] Censoring status (`confirmed_CR` vs `right_censored` vs `unknown`) explicitly coded where available
- [ ] Local validation passed:
  ```bash
  python src/validation/validate_contribution.py data/contributions/<folder>/profiles.csv --metadata data/contributions/<folder>/metadata.yaml
  ```
- [ ] Single file size is `< 50 MB` (use `zstd`-compressed Parquet or shard if larger)

### 3. Validation Output (Paste Here)
```text
(Paste output of validate_contribution.py)
```
