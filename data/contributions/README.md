# Collaborator Data Contributions (`data/contributions/`)

欢迎全球土壤学与地球系统研究合作者向 **PedoDepth-Global** 上传新的实测土壤 A 层（`A_cm`）与土体 S 层（`S_solum_cm`）剖面数据！为保证全库零空间泄漏与删失口径统一，所有新增数据请遵循下方极简三步规范。

---

## 快速上传三步法（Quick Upload Guide）

### 第 1 步：新建独立子目录
在 `data/contributions/` 下以 **`<年份>_<课题组或作者名>_<区域>`** 命名目录，例如：
```text
data/contributions/2026_tju_loess_plateau/
├── profiles.csv        # 或 profiles.parquet（单文件建议 < 45 MB）
└── metadata.yaml       # 复制自 TEMPLATE_metadata.yaml 并填写来源/协议/许可
```

### 第 2 步：按标准字段准备 `profiles.csv`（参考 [TEMPLATE_profiles.csv](TEMPLATE_profiles.csv)）

| 字段名 | 必填 | 类型 / 单位 | 说明与质检规则 |
|---|:---:|---|---|
| `profile_id` | 是 | string | 全局唯一剖面编号（建议带数据集前缀，如 `TJU_LP_0001`） |
| `latitude` | 是 | float64 (`°`) | WGS84 纬度 `[-90, 90]`，建议保留 `>=4` 位小数（`<15 m` 精度） |
| `longitude` | 是 | float64 (`°`) | WGS84 经度 `[-180, 180]` |
| `A_cm` | 至少填一项 | float (`cm`) | 矿质 A/Ap 层底界深度（不含地表 O 枯落物层），范围 `(0, 250]` |
| `S_solum_cm` | 至少填一项 | float (`cm`) | 现代连续土体（A+E+B）底界深度，须满足 `S_solum_cm >= A_cm` |
| `S_boundary_status` | **强烈建议** | enum | `confirmed_CR`（实见 C/R/M/W 底界）\| `confirmed_interval` \| `right_censored`（坑停在 A/E/B 未见底）\| `capped_250` \| `buried_2Ab` \| `unknown` |
| `max_pit_depth_cm` | 强烈建议 | float (`cm`) | 实际最大挖坑/钻孔深度（须 `>= S_solum_cm`） |
| `has_ap` | 建议 | `0` / `1` | 是否含人为耕作 Ap 层 |
| `positional_uncertainty_m` | 建议 | float (`m`) | GPS 定位精度（如 `10`、`100`、`1000`） |
| `sampling_year` | 建议 | int | 野外采样年份（仅用于元数据与年代对齐审计，**不作预测特征**） |
| `land_use_observed` | 建议 | string | 现场目视地类（`cropland / grassland / forest / shrub / bare / urban_park / wetland`） |
| `parent_material` | 可选 | string | 母质或基岩类型（如 `loess`, `granite`, `alluvium`, `limestone`） |
| `country` / `source_dataset` | 建议 | string | 国家与数据来源标识 |

### 第 3 步：本地运行自动质检脚本并提交 Pull Request
```bash
python src/validation/validate_contribution.py data/contributions/<your_folder>/profiles.csv \
    --metadata data/contributions/<your_folder>/metadata.yaml
```
验证器会自动执行：
1. 字段完整性、WGS84 坐标合法性与重复剖面检测；
2. 物理厚度范围与 **`S_solum_cm >= A_cm`** / **`max_pit_depth_cm >= S_solum_cm`** 逻辑校验；
3. 边界删失状态合法性统计；
4. **精确球面 `float64` 空间隔离校验**：自动计算您的剖面与冻结基准 `bench_val` / `bench_test` 的最短球面距离，报告满足 `>= 25.00 km` 可直接并入扩展训练集的剖面比例（`< 25.00 km` 的剖面会自动标记隔离，绝不污染冻结评估基准！）。

推送分支并提交 PR 后，GitHub Actions（`.github/workflows/validate_contribution.yml`）会自动复核并输出 Markdown 质检报告。
