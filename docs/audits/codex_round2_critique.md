**Round 2 的主实验应当是 `PtHuber → DualScale-Huber → 加入干净 CNN → 加入同一基座的空间残差校正`。A 层优先检验残差校正，S 层优先检验 CNN 和原生地形。删失头单独开实验。** 我会把土地覆盖、旧教师和特征血缘修复放在所有新实验之前。现有证据足够支持这个顺序，还不足以把三项历史增益相加，预报一次越线。

我读完了指定的三个脚本、CSV 和两个 JSON，并追溯了 Stage 9 教师和 Stage 10 栅格采样代码。本地 `results` 只有列出的三份汇总文件，没有逐点预测、sidecar 或正在运行的 `s11_4` 结果。下面的模型成绩取自磁盘。非洲 `74.5%`、Extra WoSIS A 删失 `14.4%`、土地覆盖变化 `92.9%`、教师偏差 `+6.1 cm`、潜在头均值 `317.6 cm` 属于你提供的服务器日志数值，当前 JSON 没有保存这些分项。[数据审计](<archive/global_stage11_codex/results/s11_data_audit_report.json>) · [Round 1 排行榜](<archive/global_stage11_codex/results/s11_round1_leaderboard.csv>) · [RK 与 bootstrap](<archive/global_stage11_codex/results/s11_round1_oof_rk_and_boot.json>)

## 一、先把突破目标换算成实际要省下的误差

在同一批冻结测试剖面上，当前模型均处于 `TRUE` 公式未触发上限截断的区间。由代码可得 \(R^2_{\rm TRUE}=R^2_{\rm raw}/(1-W/V)\)，其中 \(V\) 是格均观测的加权方差，\(W\) 是协议估计的格均噪声。用 CSV 四舍五入后的数值反算如下。[指标实现](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:106>)

| 冻结指标 | R1 PtHuber | 目标 | 相对 R1 要达到的误差降幅 |
|---|---:|---:|---:|
| A 点级 \(R^2\) | 0.3015 | 0.3150 | 点级 MSE 降 **1.93%** |
| A 0.1° TRUE | 0.5366 | 0.5600 | raw 约 `0.3734 → 0.3897`，格均加权 MSE 降 **2.60%** |
| S 0.1° TRUE | 0.6270 | 0.6500 | raw 约 `0.4509 → 0.4674`，格均加权 MSE 降 **3.01%** |

这给出了明确的工程目标。**S 需要再拿约 `+0.0165 raw`**。R1 的 S 双尺度 `λ=.25` 在 MSE 基座上只拿到约 `+0.0008 raw`；旧 simplex 的 S 残差校正只拿到 `+0.0019 raw`。即使两者在强基座上重现，S 仍需要新的空间信息。A 的情况更有希望，旧 simplex 的 A 残差校正拿到了 `+0.0170 raw`，量级够大，但发生在比 PtHuber 弱得多的基座上。

有四处会直接改变 Round 2 决策。

- **A 的 `83.8%` 对应 `λ=.25`。** 该比较的 TRUE bootstrap 均值 `+0.0060`，95% 区间 `[-0.0033,+0.0177]`。`λ=.50` 的 `+0.0076` 是 CSV 上的差值，JSON 没有它的 A 配对区间。S 的 `.25` 区间为 `[-0.0020,+0.0050]`。`P_gt_0` 是重抽样差值为正的比例。尤其值得重视的是，A 的验证 raw 随 `λ=0/.25/.50` 从 `0.2909 → 0.2897 → 0.2876`。我不会据现有 test 的单调性把 `.50` 选为默认值。
- **原 AFT 有一个可复现的 32 倍尺度错误。** `nll` 是 `[B,K]`，分子把 \(K=32\) 个成员全部求和，分母只数有效剖面。我抽出原函数，在同两条合成记录上只改变成员复制数，得到 `K=1: 1.17051`、`K=32: 37.45634`。原系数 `.30` 相当于给平均成员 NLL 乘 **9.6**。另外，删失项把 `z` 截在 `[-6,6]`，极端区间梯度归零；打印的深度是 `clip(exp(mean_k(mu)),1,350)`，没有使用 `sigma`，也不是 Log-Normal 期望。**本轮实测证明原实现损伤共享主干，无法据此把失败归因于 55% 删失或无界分布这一个因素。** [损失归约](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:339>) · [潜在头读出](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:444>)
- **“TrueNoCoords”和两级纯净度对照需要重命名并重跑。** `TrueNoCoords` 删除了五个显式坐标，保留了 Stage 9 的 Ap/KSSL 预测，Ap 门控还单独读取 `oob_p_ap_filled`。上游 Ap 和 KSSL 都使用过坐标，KSSL 的 A 标签映射还在折循环之前使用全部 benchmark train 的 Ap 分层分位数。`GlobalUniform` 的字符串过滤放过 `reg_best_z50_cm`，上游明确优先使用 SOLUS、iSDA。`PureExogenous` 也会放过依赖 HWSD 最大层深的 `phys_S_aerobic_wtd_cap`。此外，Pure 和 Uniform 的教师配置不同。现有成绩可作为已实现管线的比较，不能解释成单独移除坐标或土壤图的效应。[Stage 11 筛选](<archive/global_stage11_codex/s11_1_audit_data_and_censoring_sidecar.py:314>) · [Stage 9 教师与分位数映射](<archive/global_stage9/stage9_1_build_features_and_physics.py:535>) · [区域图派生公式](<archive/global_stage10/stage10_4_build_master_and_physics.py:254>)
- **RK 的历史外部差值成立，内部“真 OOF”表述需要收紧。** 当前实现是截断距离核残差平滑，没有拟合变异函数或求解克里金系统。simplex 在全 train OOF 上拟合，随后用同一批行拟合带宽、收缩和 `alpha` 并报告 train 分数。给查询折提供残差的另一个折模型还可能训练过查询折。距离过滤修复是实在的，历史 val/test 差值也是实在的；无偏的二层训练成绩需要再嵌套一层。当前 JSON 也没有 `RK vs 同基座无RK` 的配对 CI。A 的四个距离带残差相关均接近零，S 的 `+0.0174` 后面紧接 `−0.0134`，值得单独检查地区偏差、供体密度和少数大空间块的影响。[核与调参](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:683>) · [simplex 拟合位置](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:735>)

## 二、四个方向的投资顺序

| 顺序 | 方向 | 我会如何使用 5090 时间 |
|---|---|---|
| 前置 | **(d) 土地覆盖、教师与血缘修复** | 首先消除错误输入，得到可信参照。单纯教师去均值的下游收益预期低。 |
| 1 | **(a) PtHuber / DualScale-Huber，80% 折训练，独立全量重训，配对残差校正** | A 的主攻方向。保留全量 PtHuber 参照，分别测损失、训练量、残差贡献。 |
| 2 | **(c) 嵌套 CNN 两列 + 原生 GLO-90** | S 的主攻方向。CNN 用已有切片先跑；新地形单独加入，测出两者互补性。Stage 10 到 R1 的 `−0.0045 pt` 同时跨了教师、预处理和模型配置，不能作为 CNN 贡献估计。 |
| 3 | **(b) 观测体制 MoE 与有界生存头** | 针对冻结 `S_solum_cm`，我押轻量 MoE 优先；针对现代连续 solum 边界，我选有界生存头。两者各自与相同基线成对。 |

### (a) 双尺度、满量训练与残差校正怎样组合

**保留两条预测线。** `Fold80` 是五个各用最多 4/5 数据的模型，每折三个种子，对外取 15 个预测的平均。`Full100` 是在 26,675 条 benchmark train 上独立重训的三个种子。折集成能减少方差，每个成员仍只见过 4/5 数据。R1 的 `PtHuber` 本身也是同一架构三个种子平均，A/S 分别按 val 选择 checkpoint。它比 Stage 9 最佳 A 点级高约 `0.0004`，应表述为点估计略高。[R1 训练与 checkpoint](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:486>) · [Stage 9 基准](<archive/global_stage9/results/stage9_global_leaderboard.csv>)

主损失按以下规格写。\(e_{itk}=(\hat y_{itk}-y_{it})/s_t\)，\(s_t\) 仅由当前拟合折计算。每个目标只计该目标有效标签，\(n_{ct}\) 是格内有效数，\(K=32\)。

\[
L_t=(1-\lambda_t)\frac{\sum_{i,k}H_{1.6}(e_{itk})}{N_tK}
+\lambda_t\frac{\sum_{c,k}n_{ct}\,\tfrac12\bar e_{ctk}^{\,2}}{N_tK},
\qquad
L=L_A+L_S+0.20L_{\rm aux,Huber}+0.15L_{\rm hasE,BCE}.
\]

格级用半平方损失，使小误差区的曲率与 PyTorch Huber 一致；既有代码的格级项是整平方，直接开 `use_huber=True` 会改变同名 `λ` 的相对强度。整格入 batch，按目标 mask 后以 FP32 做 `index_add_`。不同大小的完整格 batch 应按有效样本数累计或归一，特别留意超大格和末批。主对照预设 **`(λA,λS)=(0,0)` 与 `(.25,.10)`**。可以在训练折内加一个 `(.25,.25)` 灵敏度检查；这三个值都是 Round 2 设计值。先保留格均 MSE，因为冻结 raw 直接按格均平方误差计分。[现有整格 sampler 与 loss](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:290>)

**空间切分必须覆盖所有上游有标签环节。** 对外折 \(F\)，定义 \(D=\mathrm{train}\setminus F\)，核验 `component/site/cell` 互斥，并用 float64 球距逐折验证 25 km，必要时剔除缓冲区供体并记录实际比例。三个磁盘距离只证明 train/extra/val/test 之间相应的最短距离。每个外折必须在自己的 \(D\) 内生成 CNN、Ap、KSSL、SR、教师校准和任何有监督变换的内层 OOF，再训练 TabM；给 \(F\) 的特征仅由 \(D\) 拟合。Extra 教师的训练供体同时远离外折和当前内层接收折。将 `fit_ids, selection_ids, donor_ids, target_transform_ids, receive_ids` 写入缓存清单。旧 S9 列来不及重训就从所有配对组连同 Ap 门控一起去掉，历史 R1 成绩另外保留。

**残差校正这样验。** 在每个 \(D\) 内做交叉拟合，得到 \(r_j=y_j-\hat y^{\rm innerOOF}_j\)。预测 \(F\) 时，供体只能来自 \(D\)，且生成 \(r_j\) 的全流程均未使用 \(F\)。只在 \(D\) 内确定超参数，外折负责给出配对成绩。第一轮可直接固定 R1 的 A `(160 km,1.5,0.5,0.1984)`、S `(50 km,1.5,0.5,0.1234)`，各与 `alpha=0` 对照，避免再扫 24 组。保留 `[25,600] km` 预过滤、最多 64 个近邻、无供体校正为零。分洲报告覆盖率、最近距离、有效供体数 \(n_{\rm eff}=(\sum w)^2/\sum w^2\)、有无校正的均值偏差和成对误差。[现行距离核公式](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:698>)

最后分别输出 `Fold80`、`Fold80+RK`、`Full100`、`Full100+RK`。最后一项使用同配方交叉拟合所得残差库，是把 OOF 残差迁移到全量模型；**全量模型在自身训练点上没有真正的 OOF 残差**。可在外折中模拟“以 \(D\) 全量重训、用 \(D\) 内 OOF 残差修正 \(F\)”来验证这次迁移。强 Huber 基座上的残差增益由这一对决定。

### (b) 冻结 S 用观测体制 MoE，潜在现代边界用有界生存头

**先修 sidecar，再解释任何删失成绩。** `first_cr_top` 被计算后没有用于上下界；前一层底和下一层顶即使有空档，代码也把前一层底当作精确事件。`C/R/M/W` 共用 `confirmed_CR`；界面之后出现任何 `A/E/B` 都记作 `buried2Ab`，`is_buried()` 没有参与该判断。KSSL 缺原始层序会落到 `unknown`，而 A 教师使用 `A_status != "right_censored_A"`，于是 unknown 也进入所谓 `conf`。建议保存 `last_modern_bottom, first_boundary_top, boundary_master, gap_cm, overlap_cm, post_boundary_AEB, burial_suffix, depth_resolution, status_known`；连续且吻合的界面记精确事件，有间隙记区间，不可判定者只参与冻结标签监督。使用固定 WoSIS 字段名并对 `BC/CB/B-C/2Ab/IVBt`、负深度、倒置和重叠层做小样例测试。[层序解析及分类](<archive/global_stage11_codex/s11_1_audit_data_and_censoring_sidecar.py:176>) · [教师筛选](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:188>)

**冻结分数挑战者 `S_RegimeMoE`。** 用可制图 \(X\) 预测 \(g=\sigma(u(X))\)，设 \(\hat S_{\rm obs}=m(X)+(1-g)d_0(X)+g d_1(X)\)。沿用双尺度主损失；在明确的 `right_censored` 和连续确认两类上，加 `0.05 × BCE(g,r)`，对两个偏移头加 `0.01 × mean((d/s_S)²)` 收缩，初始偏移为零。`unknown/buried/capped` 仍参与冻结主损失，首版不参加二类门控监督。推理只用 \(g(X)\)，坑深、真实状态、调查来源都不入特征。与同参数量的无门控 S 头配对，报告按洲门控 Brier、冻结 S 格均误差和确认组误差。这个门控预测的是“调查记录以何种方式结束”的概率，高删失概率不等于深土概率。

**现代边界挑战者 `S_BoundedHazard`。** 保留冻结 A/S 回归头独立读出。潜在量明确定义为 \(D=\min(D_{\rm modern},250)\)。可用 25 个区间 hazard 覆盖 `[1,10),[10,20),…,[240,250)`，剩余生存质量单列为 **250 的点质量**。令 \(p_b=h_b\prod_{j<b}(1-h_j)\)，\(p_{250}=\prod_j(1-h_j)\)。首版约定各区间内均匀，预测 \(\sum_b p_b\,\mathrm{mid}_b+250p_{250}\)，自然落在 `[1,250]`。具体似然为：

- 确认事件按记录精度取窄区间 \(I\)，或直接使用审计得到的界面区间，损失为 \(-\log P(D\in I)\)。
- 右删失下界 \(L<250\) 用 \(-\log P(D>L)\)，落在箱内时保留该箱剩余比例。已知达到 250 的封顶样本用 \(-\log p_{250}\)。这个端点约定避免出现 `P(D>250)=0`。
- `unknown` 跳过生存损失；`buried` 仅在现代界面证据可验证时参加。按有效剖面数 **和 K** 归约，FP32 `logsigmoid/logsumexp`。先以 `detach(backbone)` 验证头能学习，再单独试 `L_total += 0.03 × L_surv`，记录共享主干的梯度范数比。[离散生存似然原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6348952/)

同时报告冻结 S、现代界面 MAE/偏差、删失下界违反率、250 点质量及按洲校准。R1 的 `Test_S_confirmed_ptR2` 用的是 **confirmed 含 buried 子集上的冻结 `yS_raw`**，需要另加真正的现代界面指标。原观测 A/S 头彼此独立，`S<A=0.00%` 是这次测试的经验结果；若要对发布预测作硬约束，要先查冻结真值是否有例外，并单独报告投影前后成绩。[当前确认组评价](<archive/global_stage11_codex/s11_2_round1_codex_experiments.py:129>)

### (c) 干净 CNN 与十分钟补采

**CNN 可以先于下载开跑。** 复用服务器的 `stage10_all_01deg_patches_10x30x30.npz`，读取 `cell_keys,has_dem,has_wc`；缺键显式 mask，修掉旧代码 `get(key,0)` 静默借用第 0 张图。沿用局部卷积、格内相对位置 `rx,ry` 的 `grid_sample` 与格内池化，移除 `geo3` 和对外输出的六维 embedding。两个输出统一是 cm 尺度的 `cnn2d_A, cnn2d_S`。第一轮仅用 benchmark train，固定 18 epoch，增强同步变换图像和采样点。旧脚本直接用将要产出 OOF 的 `f_va_bench` 选最佳轮次，新版要切断这条路径。缓存键至少含外折、内折、训练 ID 哈希、标签版本和切片版本。[旧 CNN 的坐标与键映射](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:55>) · [旧 CNN 选轮次](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:314>)

| 十分钟预算顺序 | 实际补什么 | 项目里已有数据的差别 |
|---|---|---|
| **1. AWS GLO-90 原生地形** | 按 1° tile 合并请求，原生 COG 加跨瓦片 halo；用实际米制间距算坡度、约 270/900 m TPI、局部高程百分位、起伏度和带单位的曲率。 | Stage 10 主切片实际是 Terrarium `zoom=8`，已有 CopDEM 主要为北美分支。补全球原生坡位对 S 最值得测。GLO-90 是 DSM，高纬经向像元间距随瓦片而变。[切片来源](<archive/global_stage10/stage10_3_extract_01deg_2d_patches.py:76>) · [GLO-90 COG 规格](https://copernicus-dem-90m.s3.amazonaws.com/readme.html) |
| **2. WorldCover 2021 原生窗口** | 按 tile 和内部块合并读取，提取点类别、约 100/300 m 的各类比例、熵、边缘密度与有效面积。 | Stage 9 将 3° tile 读为 `1800×1800`，Stage 10 使用 `overview_level=4`。已有列名含 `10m`，多数这类窗口的实际采样分辨率更粗。已有位置精度字段可做分层，尤其检查精确点是否受益。[旧读窗](<archive/global_stage9/fetch_global_3_worldcover_and_isda_africa.py:65>) · [ESA WorldCover 数据](https://esa-worldcover.org/en/data-access) |
| **3. Sentinel-2 光谱** | 有缓存时先用 ESA 已发布的年度 NDVI/SWIR 合成做独立挑战者；真正的多年裸土产品另排作业，用同景云影/雪/水掩膜、裸土判据、有效景数和分位数。 | ESA 的 SWIR 年度合成为 20 m；年度合成值本身不保证来自裸土，也不能用不同日期的独立波段分位数重建同景水分指数。[ESA 合成产品说明](https://esa-worldcover.org/en/data-access) |

十分钟是**服务器 I/O 预算**。先用不看标签的跨洲 tile 样本做 60 秒吞吐实测，按剩余唯一 tile 数和缓存命中率外推；预计超时就交付完整试点、覆盖表和可续传缓存。正式成对比较固定相同剖面集合，并带原生数据缺测 mask，避免只在容易下载的地区评出增益。这里没有服务器带宽实测值，不能承诺十分钟完成全球提取。

### (d) 土地覆盖和教师校准

**`92.9%` 先做同坐标双源复核。** ESA CCI 历史图的上游代码按 overview 宽度动态选层，`is_cat=True`，中心查值，缺测时邻域众数填补。源码没有证明它固定选 `ov=4` 或显式双线性插值；预建金字塔、两年的类别映射、像元对齐和独立填补都有可能造成异常。先在各洲按“旧标记变化/未变化”分层抽点，保存两年原始值、合法码、NoData、CRS、transform、像元中心、overview 倍率和原生值。用同版本 ESA CCI 两期原图、统一图例、原生最近邻重新采样。逐年验证码表，做同年自比为零、两年有效覆盖交集、细类与粗类转移矩阵；禁用跨空洞补类。修复前同时隔离两期原始列、变化列及其派生项。**只删变化 flag 留下两列坏类别，模型仍能重建它。** [实际 CCI 读取](<archive/global_stage10/stage10_2_earth_system_covariates.py:123>) · [ESA CCI 1992–2015 产品及图例](https://maps.elie.ucl.ac.be/CCI/viewer/download/ESACCI-LC-QuickUserGuide-LC-Maps_v2-0-7.pdf)

**教师 `−0.18` 不能全归因于一个可释放的大增益。** 如果 `+6.1 cm` 与 `−0.18` 确实取自同一冻结 A 测试样本，根据 R1 的 RMSE 和 \(R^2\) 可反推 \(\mathrm{Var}(Y_A)\approx160\ {\rm cm}^2\)。即使用该测试集真实偏差作事后最优平移，教师裸 \(R^2\) 也仅约 `−0.18 + 6.1²/160 ≈ 0.05`。而 TabM 的 `RobustScaler` 本来就基本消除常量平移，树分裂也基本不受它影响。**我会把 GPU 时间给条件残差和来源口径，去均值只做便宜对照。**

具体跑 `无教师 / 现有 raw 教师 / 折内条件校准教师`。条件校准用外训练集内诚实教师 OOF，拟合低自由度 `y=a+b·teacher`，需要时加向全局收缩的来源或可部署生态分层截距；可对 OOF 主模型残差检验教师的额外解释量。另算 train-ECDF rank 作为单列替代，固定训练 ECDF 后映射接收样本。报告原始偏差、斜率、Spearman、各来源有效数和最终 TabM 配对差。`confirmed_A`、`unknown_KSSL`、`right_censored_A` 分开计数。真实 Ap、坑深和调查状态均只用于训练审计。

## 三、`s11_4` 审稿结论

**正在运行的作业可以保留为探索结果。当前最不宜写进摘要的三项是“2D ALE 交互”“空间置换显著”和“DML 识别了四因子机制”。** 我用脚本里的实际函数做了两个小复核，分别验证了错分血缘和打印方程失真。以下修改按影响排序。

| 问题 | 代码里实际发生的事 | 应如何修 |
|---|---|---|
| **1. 因子血缘污染 control** | 实测 `classify_ancestors("phys_S_weathering_x_age") → ∅`，可进入 `C_geo`，上游却用了温度、降水与地形；`phys_S_aerobic_wtd_cap → ∅`，上游用了 HWSD；`phys_A_crop_x_erosion_c01 → {L}`，上游还用了降水和坡度。`phys_heimsath_heq_fixed` 又被统一加上 L，实际公式没有土地利用。 | 从生成公式递归追踪 `parents, source_product, geographic_coverage, uses_soil_survey, uses_coordinates, uses_labels`。未登记列不进入归因。对每个 coalition 自动断言全部祖先获准，`C_geo` 和 `C_soil` 分别用来源白名单。`clean_MAT/MAP` 的单位也改为资料元数据判定，核验 CRU 月量与年量。[归因分类器](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:90>) · [上游生成公式](<archive/global_stage10/stage10_4_build_master_and_physics.py:201>) |
| **2. Shapley 公式可保留，解释和不确定度需补** | 四组 16 子集的标准 Shapley 权重正确。`inter_empty` 只算其他组全部缺席时的二阶差分；`LOFO` 是在其余三组已给定下的预测掉分。TreeSHAP 把复合列均摊给祖先，再算 `mean(abs(sum))`，这是人为分摊，现有表也没有按洲输出。 | 固定共同样本、训练预算与种子，保存 16 组逐点预测。在每次同一空间块重抽中重算 16 个价值及 Shapley、LOFO、六个交互，验证全精度 `sum(phi)=v(full)-v(empty)`。若报 Shapley interaction，对其余两组所有子集加权二阶差分；另报原来的 empty-context 值。TreeSHAP 单列报告复合特征与按洲结果，保留负贡献。[Shapley 实现](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:203>) |
| **3. 两种“空间置换”各有错误** | 特征置换用 `src[arange(len(dst)) % len(src)]`，块长度不等时重复或丢弃供体行，且复合列与未移动父变量会矛盾。SR 零检验创建 `perm_map` 和 `blk_means` 后都未使用，真正执行的是逐格打乱；真实搜索 `45×280`，零搜索 `25×140`，还使用真实 val 标签选式并反复查看 test。仅三次，即使设计正确，最小 Monte Carlo p 也只有 `0.25`。 | 特征扰动使用有共同支持、块形状/规模可匹配的供体，交换原始驱动后一致重算派生项，报告可匹配比例。SR 条件零假设在训练/确认设计内保留 `C_geo` 信号，对可交换的整块残差实施随机化；不等长且无法交换时，只有在相应误差对称/独立块假设可辩护时才用块符号翻转。每次重跑与真实流程相同的发现、选式和评分，预设 `B=999`，报告 `(1+#null≥obs)/(B+1)`。开发期间不读 test。[特征置换](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:269>) · [SR 零检验](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:764>) · [块可交换性原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/) |
| **4. 2D 输出是分组均值，1D 曲线也有偏差** | 2D 表只算双分位格的 `obs_mean/pred_mean`；闭区间两端都含等号，大量零 crop 会重复计数。1D 将累计到上边缘的效应标在 midpoint，各 bin 等权中心化，跳过稀疏 bin 后继续累积。空 bootstrap 箱用原均值填回，压低不确定度。 | 2D 在每个有支持格算四角差 `f11−f10−f01+f00`，按格内条件分布平均、双向累积、去掉低阶主效应并中心化。去重复边界，用半开区间；零膨胀驱动可拆“有无”和正值强度。1D 对齐边界或插值至中点，按样本质量中心化，稀疏箱合并，空间重抽每次重新中心化。注明是固定模型的点态区间；若宣称模型拟合也稳定，需跨折重训或重抽重训。[1D 实现](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:336>) · [2D 实现](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:441>) · [ALE 原文](https://academic.oup.com/jrsssb/article/82/4/1059/7056085) |
| **5. 土地利用替代的支持和解释** | `src≥.35` 保证有供体，未验证完整组成闭合、受体容量、缺测或转移后的联合支持。上下游省略了部分地类；独立 `clip` 掩盖异常。单独改变 `wc01_crop` 的 1D ALE 也会破坏组成约束。静态 WorldCover 与历史剖面之间还有年代错位。 | 包含 `built/other` 和全部有效地类，先验证闭合与 NoData；筛 `src≥δ,dst≤1−δ`，直接一减一加并断言总和。按洲、气候和坡度查转移后在训练分布的邻近支持，报告剔除率、固定共同人群及其分母。用同一变换重算土地派生列，给出同组分的空间成对区间。结论写“在有支持样本上的模型预测替代差，单位 cm”。[替代实现](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:403>) |
| **6. DML 有交叉拟合 nuisance，选式偏差仍在** | 前四个 \(\phi\) 用全 train 的 \(Y\) 和 val 选定，然后在同一 train 上估计系数；`RidgeCV` 未传空间切分。`betas_5fold` 是各折子样本回归，脚本没有实施留一洲。两边残差化不能自动消除选式偏差、共线性或未测混杂。 | 独立空间**发现集**选并冻结 AST、常数、方向和候选数；在互斥**确认集**针对固定 \(\phi\) 交叉拟合两套 nuisance。估计预定义部分线性矩条件，按 component 给稳健区间、报告秩和条件数。若保留 ridge，报告收缩预测系数。LOCO 要把整洲从发现、定参、拟合全部剔除后迁移评价。冻结 S 与已确认现代界面分开统计，且报告各洲确认率。[DML 与折系数](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:730>) · [DML 原文](https://onlinelibrary.wiley.com/doi/10.1111/ectj.12097) |
| **7. 论文方程不等于执行方程** | 原函数实测，打印 `(E)^2` 在 `E=10` 时执行值为 **64**；打印 `sqrt(max(E,0))` 在 `E=0` 时执行值为 **0.01**。乘法也有未打印的 clip。`best_short` 是复杂度 ≤9 内的最小 val MSE，没有算 1-SE。实现为单种群、Nelder–Mead，未见实际 SymPy 简化、多岛、单列物理基准。 | 把 AST、完整精度常数、输入变换、单位和保护算子作为唯一可执行定义，自动生成印刷式，在边界值和留出样本上断言一致。候选按空间块估计验证误差 SE，选“最佳误差 + 1 SE”内最短式，清除被支配解。补固定物理式、空间调参 Ridge/GAM。分别报告 \(f(\bar X_c)\) 与 \(\overline{f(X_i)}\)，代码目前计算 `p_sr_c` 后未用于官方格级输出。[算子与打印](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:513>) · [1-SE 与跨尺度评价](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:707>) |
| **8. Path B 的 SR 文件不能直接作下一层外折输入** | 某行自己的 SR 预测排除了本折，但另一折训练行的 SR 公式可能从本外折标签学到。`sc_be` 读取后也未用于任何四因子或 SR 分层。 | 如需测试 SR 对预测的贡献，按与 CNN 相同的 `outer → inner` 规则重新生成，每个外折独立缓存。原运行结果保留为探索记录。优先修复可发表的公式、确认集和零检验，再为 SR 争取主模型算力。[Path B](<archive/global_stage11_codex/s11_4_four_factor_attribution_and_sr.py:782>) |

## 四、立即上机的实验清单与验收

以下是我建议预注册的最小队列。沿用 R1 `K=32, width=448, blocks=3, dropout=.38, AdamW(lr=.0015, wd=.028), batch≈512, seeds=(42,137,2026)`。主配对统一 **32 epoch cosine、单一末轮 checkpoint**，避免 R1 中 `λ` 同时改变训练损失和选轮指标。若采用早停，先在外训练集内部确定轮数，再用该外训练集全部可用行重训。保存每种子结果、预测、折清单和样本数。固定 epoch 是本轮实验设计，需要用同规则的 H0 重建参照。

| 运行 | 与哪组配对 | 唯一变化与交付 |
|---|---|---|
| **H0** | 历史 R1 另列 | 修复血缘、折内教师、分类图后的 PtHuber。产出 `Fold80`、`Full100`，建立可信参照。 |
| **H1** | H0 | 仅加入 `λA=.25, λS=.10` 格均半平方项。H0/H1 均做 `±RK`，直接测损失与 RK 的交互。 |
| **C1** | H1 | 仅加入嵌套 `cnn2d_A/S`。轻量单种子 CNN 特征在相同折内缓存，供三个 TabM 种子共享。 |
| **D1 / CD1** | H1 / C1 | 分别加同一份原生 GLO-90。由 H1、C1、D1、CD1 四组判断地形与图像信息是否重叠。 |
| **B1 / B2** | 同一干净基座 | 分别只加 `S_RegimeMoE`、`S_BoundedHazard`。另做一次修掉 `/K` 的 AFT 小对照，以区分实现错误与分布假设。 |
| **T1** | 相同原始教师基座 | 只换折内条件校准；CPU 先检验相对无教师的额外解释量。 |
| **Final** | 锁定 H0 与历史 R1 | 仅合并通过开发验收的模块，锁定 `Fold80` 或 `Full100` 以及各目标 RK 开关，再生成最终外部预测。 |

**验收规则建议在开跑前写入配置。**

1. **开发只用 train 嵌套空间 OOF。** 以 S 的 `0.1° raw` 为主要终点；A 联合看 `ptR²` 与 `0.1° raw`。建议单模块晋级门槛为目标 raw 至少 `+0.002`、同目标点级退化不超过 `0.002`、五个外折至少三个同向。A 主攻模型另要求点级正增益。门槛用于分配算力；最终统计支持另看区间。
2. **成对 bootstrap 使用完全相同的剖面和空间块。** 先断言每个 `cell01` 只属一个重抽块；若违反，先合并共享格的块。2,500 次同抽样重算 pt/raw/TRUE，报告有效重复数，同时报格等权、`n_c≥2/3/5`、洲别、定位精度、删失状态及移除最大块的敏感性。`TRUE` 使用合并格内方差作噪声校正，绝对值依赖该假设，raw 和实际 `cm²` 降幅应并列。
3. **选择和确认分开。** val 对锁定组合做一次复核；已反复公开成绩的 test 可继续做冻结协议对比，其结果应标明历史已阅。论文中的独立突破声明，另以从未用于决策的空间块或外部地区确认。分别表述“点估计过线”“相对 H0 的成对 95% 区间下界大于零”“绝对分数区间下界过线”，三档证据强度不同。
4. **开跑前加四个回归测试。** 同一成员复制 32 次，辅助 NLL 不变；关闭或置乱某个外折的标签，该折预测逐项不变；分类栅格同年自比变化为零且原生类码合法；SR 的打印式/序列化执行器与训练执行器在边界样本上一致。另把 R1 目前只打印的删失分项、AFT 诊断、教师偏差和栅格 QA 写入 JSON。

**首批作业只排 `H0/H1 × ±RK` 和 `C1`，同时让 CPU 做土地覆盖复核与 GLO-90 吞吐试点。** 这批结束后就能回答两个最值钱的问题：A 在强 Huber 基座上究竟还剩多少可利用的空间残差，以及两列严格嵌套的影像预测能否实际缩小 S 所需的 `3.01%` 格均 MSE 缺口。