# Stage 10 技术评审

**S 层值得立即冲击全球 0.1° TRUE = 0.65。A 层的首要问题是证明相对 Stage 9 有可重复增益。** A 的 Stage 9 `SingleGlobal_RK` 已经达到 `ptR²=0.30111、TRUE=0.5324、RMSE=10.562 cm`。Stage 10 对应为 `0.3019、0.5371、10.56 cm`，Train–Test Gap 却从 `0.1868` 增到 `0.2184`。两代模型的配对空间 bootstrap 给出 A 点级增益均值 `+0.0009`，95% 区间 `[-0.0109,+0.0130]`。相对 Frozen-164 的进步成立，相对上一代的点预测突破尚未建立。[Stage 9 榜单](<archive/global_stage9/results/stage9_global_leaderboard.csv>) · [Stage 10 配对区间](<archive/global_stage10/results/stage10_bootstrap_ci_dual_as.json>)

我读取了列出的 11 个核心脚本、同目录的 Stage 10 地球系统协变量脚本、全部六份结果，并追查了 Stage 9 的冻结标签和教师来源。本地榜单有 **84 行，A、S 各 42 行**。本地副本没有逐剖面 parquet、原始层序 zip、预测 parquet 和远端训练日志，因此可以核对算法、汇总数和表间关系，不能据此独立复算最小距离、删失率、逐点违约率或教师裸分。以下没有把任何新方案的预期收益写成实测结果。

## 一、先确定真正要击败的模型

| 目标与模型 | Train R² | Val R² | Test ptR² | Train–Test | RMSE，cm | 0.1° raw wR² | 0.1° TRUE wR² | 100 m 子集 ptR² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Frozen-164 | 0.4550 | 0.1957 | 0.2327 | +0.2224 | 11.07 | 0.2987 | 0.4292 | 0.2122 |
| A · GlobalSimplex + RK | 0.5203 | 0.2569 | **0.3019** | +0.2184 | **10.56** | **0.3738** | **0.5371** | 0.3012 |
| S · Frozen-164 | 0.4417 | 0.2197 | 0.2485 | +0.1932 | 51.03 | 0.3163 | 0.4399 | 0.2622 |
| S · TabM T4Teacher | 0.5815 | 0.3244 | **0.3802** | **+0.2013** | **46.35** | **0.4562** | **0.6343** | 0.4085 |
| S · GlobalSimplex | 0.6103 | 0.3352 | 0.3796 | +0.2307 | 46.37 | 0.4551 | 0.6328 | **0.4086** |
| S · RegionAdaptiveGate | 0.6085 | 0.3351 | 0.3797 | +0.2289 | 46.37 | 0.4551 | 0.6328 | **0.4086** |

S 的 `0.3802 / 0.6343 / 0.4085` 属于同一 TabM 配置的三随机种子集成。`0.4086` 属于融合模型。`Circa 100 m` 是档案里的定位精度类别，无法据此把子集相对全球的差值解释为提高 GPS 精度的收益。另一个容易忽略的细节是融合权重是在 val 上拟合的，所以融合行的 `Val R²` 包含拟合这一步的收益，和单模型 val 分不能直接按同一把尺子排名。数据来自 :codex-file-citation{path="archive/global_stage10/results/stage10_dual_as_leaderboard.csv" artifact_kind="workbook" purpose="source"}。

## 二、八个会改变科学结论或下一轮优先级的缺陷

### 1. 最严重的漏洞在多层 OOF。下游所谓“折外特征”存在返回本折标签的信息路径

`5` 的第 314–327 行用 **即将接收 OOF 预测的 benchmark 折** 的 A/S 标签挑 CNN 最佳 epoch，再给该折输出特征。`5b` 的第 105、132–145 行又把这些 CNN 输出送进 Extra 教师。给 benchmark 折 \(f\) 生成教师特征时，CatBoost 训练所用的 extra 折 \(g\ne f\) 的 CNN 特征，可以来自训练过 benchmark 折 \(f\) 标签的 CNN。还有一条更短的路径：extra 标签的分位映射预先使用了全体 benchmark train 的标签分布，包含 \(f\)。**仅在最后一层排除折号，无法使整条链折外。** 这证明了内部 OOF 不严格，尚不足以断言冻结 test 标签进入训练。[CNN 选模与回填](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:314>) · [教师输入与分折](<archive/global_stage10/stage10_5b_teacher_and_advanced_deep.py:99>) · [标签校准](<archive/global_stage10/stage10_4_build_master_and_physics.py:283>)

最近 benchmark 点所属折也不能保证 extra donor 距接收折所有点 ≥25 km。原始扩样对外部 val/test 确实做了 `25.05 km` 筛选和 `25.00 km` 断言；内部教师只做最近折赋值。上游对冻结 benchmark 原有距离的断言甚至是 `>=24.99`。应保留冻结行，用经纬度 float64 对**实际进入每个模型的 donor 并集**重新计算距离，记录未舍入最小值，并对每个外折重新生成所有监督派生列。代码中已有可复用的“先取候选，再对本折做 25 km 球面距离排除”实现。[扩样对外审计](<archive/global_stage10/stage10_1_expand_measured_profiles.py:201>) · [原基准距离断言](<archive/global_stage9/fetch_global_1_local_and_s_layers.py:46>) · [可复用的距离排除](<archive/global_stage9/stage9_1_build_features_and_physics.py:411>)

CNN 还把五个独立网络的六维隐向量逐维平均给 val/test；train 每行只拿本折网络的六维。独立网络的第 3 隐维没有对齐的语义。下一轮先只保留有统一单位的折外 A/S 预测，再比较共享冻结编码器的 embedding。`NoCoords` 也应改名或重做：它只删除五列显式坐标，CNN 自身读取 `sin(lat)、cos(lat)、|lat|`，学生还保留含坐标的 full 教师输出。[纬度输入](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:65>) · [隐向量折间平均](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:323>) · [NoCoords 列表](<archive/global_stage10/stage10_5b_teacher_and_advanced_deep.py:321>)

### 2. 当前消融无法分配功劳，若干高贡献列的制图可用性也缺少验证

- **B1 已经用到 patch。** `T1` 包含全部 `phys_cols`，其中地形与侵蚀公式直接读取 `pt01_slp、pt01_curv、dem01_*、wc01_*`。B1→B2 的 `+0.0021 A / +0.0032 S` 点级增量，只是继续加入显式 patch 描述量和 CNN 特征后的条件增量。
- **B2→B3 同时加了两类信息。** 实际进入 B3 的是 `T4`，含区域高分层，也含 `oob_p_ap、oob_na_kssl_A_cm、oob_na_kssl_S_cm`。实测 `+0.0295 A / +0.0806 S` 不能全归给高分辨率遥感。
- **B3→B4 同时换了样本、标签、权重和特征。** 特征从 `871` 变成 `734`，点级下降 `−0.0250 A / −0.0146 S`，不能据此判定扩样无效。B5 和 B3 更接近，但 CatBoost 的 `rsm` 也从 `0.45` 换到 `0.42`。B5 相对 B3 的点级变化只有 `+0.0013 A / −0.0004 S`。连名为 Frozen-164 的 B0 实际也是 169 列，上游显式补了五个坐标。[特征依赖](<archive/global_stage10/stage10_4_build_master_and_physics.py:329>) · [B0–B4 实际调用](<archive/global_stage10/stage10_6_dual_as_trees_and_ablation.py:162>) · [B5 配置](<archive/global_stage10/stage10_6b_lgb_xgb_dual_as.py:155>) · :codex-file-citation{path="archive/global_stage10/results/stage10_ablation_ladder.csv" artifact_kind="workbook" purpose="source"}。

最重要的制图对照是 **仅用可从坐标和统一制图年份重新生成的环境层**，与 **额外使用土壤调查图先验** 的成对实验。`gn_ch_cw_a_cm` 由 USDA 地图单元代表性分层记录直接算出 A 厚，再按组分比例加权；它是有价值的同目标调查先验。iSDAsoil 的发布论文也列出了 ISRIC 非洲历史剖面等训练来源。现有代码不能证明这些产品与持出剖面的原始调查完全独立，也不能仅凭同源可能性认定已经泄漏。严格零泄漏主结果应仅纳入能证实来源独立的产品，其余单列敏感性结果，并递归移除依赖它们的教师、交互项和覆盖标志。[gNATSGO 的 A 厚构造](<archive/scripts/fetch_expA_gnatsgo.py:303>) · [Stage 10 的直接交互项](<archive/global_stage10/stage10_4_build_master_and_physics.py:262>) · [iSDAsoil 训练资料](https://www.nature.com/articles/s41598-021-85639-y)

还有一个可以当天执行的验收：给一个从未入库的经纬度，只传地图年份，尝试生成完整预测。旧特征清单出现过 `history_sampling_year_known`，Stage 9 原样继承冻结列，Stage 10 的黑名单没有这一项。当前副本缺少运行时 `stage10_feature_groups.json`，需在服务器逐列核实它及其派生量是否进入本次模型。所有按 `profile_id` 回填的教师、历史气候窗口和区域层，也要能在陌生坐标上按相同规则重建。实测 S、层数、调查员、数据集 ID、定位精度只进入标签构造或离线审计表。[旧清单](<archive/results/feature_manifest.json:119>) · [冻结列继承](<archive/global_stage9/stage9_1_build_features_and_physics.py:50>) · [Stage 10 黑名单](<archive/global_stage10/stage10_4_build_master_and_physics.py:344>)

### 3. S 的主要标签问题有三种，普通回归把三种都当作精确边界；A 教师也受同类问题影响

冻结 S 的实现是 `max(lower_depth of A/E/B).clip(1,250)`；extra WoSIS 使用同一核心规则。一个 `B:60–150，记录终止`、一个 `B:60–150，C:150–180`，都生成 150。前者可能只给出下界，后者有边界证据。若 C 以下还有埋藏 `2Ab`，首字母规则还可能把古土壤底部算进现代 solum。真实深度超过 250 又被人为封顶。这分别是**野外右删失、层序定义错误、代码截顶**，必须用不同状态表示。100、150、200 cm 的直方图尖峰只能提示审核，不能自动把该深度的所有记录判为删失。[冻结标签构造](<archive/global_stage9/fetch_global_1_local_and_s_layers.py:105>) · [extra 标签构造](<archive/global_stage10/stage10_1_expand_measured_profiles.py:92>)

A 扩样解析器允许“最后一条仍是 A、没有后继层”的剖面以精确厚度入库，也没有检查连续 A 记录间的深度空档；S 主层名去数字前缀，A 的逐层判断却直接 `startswith("A")`。`S_B_thk_cm=max(bottom)-min(top)` 会跨过不连续 B 层之间的间隔，未识别 B/E 常被填成 0 后作为辅助监督。WoSIS 文档还说明历史剖面使用过不同深度零点。因此硬加 `S≥A` 前，先审计 A 厚度和 S 底深是否都已换到同一参考面。[A 解析与辅助标签](<archive/global_stage10/stage10_1_expand_measured_profiles.py:104>) · [WoSIS 深度与采样协议](https://essd.copernicus.org/articles/16/4735/2024/)

**为什么 Extra 教师的 A 只有 0.0705，S 有 0.2029？** 两个裸分来自题述，脚本只打印到 stdout，六份结果没有独立教师行。可以证实的差异有四项：extra 有效 A 仅 `23,994` 个，S 有 `31,291` 个；A 受到表层起点、过渡层、耕作层及是否挖穿 A 的共同筛选；A 的分位映射只按来源×`has_ap`，代码注释写的洲分层没有实现；教师要求 extra 特征覆盖率 `>70%`，因此排除了许多局地信息。S 的地理梯度和调查挖深协议都可能更容易预测。分辨这两种解释的实验是在**同一批有 A/S 双标签的 extra、同一特征、同一空间折**上，交叉比较原始标签/协议校准标签、全体/已确认边界、原始地理组成/重加权地理组成，并报告各洲均值偏差、校准斜率和 RMSE。裸 R² 的差值无法作这个归因。[教师覆盖门槛与裸分输出](<archive/global_stage10/stage10_5b_teacher_and_advanced_deep.py:104>) · [实际分位映射](<archive/global_stage10/stage10_4_build_master_and_physics.py:283>)

### 4. 若干所谓“点级物理量”丢失了尺度、单位或有效性信息

| 代码事实 | 对模型和归因的后果 | 修复 |
|---|---|---|
| `2b:125–151` 优先取全球宽度 ≤6,000 的 overview，再以测点为中心取 3×3 窗口。覆盖 360° 的 6,000 列栅格每列已约 0.06°。 | 文件名中的 250 m 与实际提取支持尺度脱节。同一 0.1° 像元内不同点可得到不同的 `_c01`。 | 按 COG block 批读原生窗口。点值、点中心邻域、与固定像元相交的面积加权均值分别输出，保存实际 transform 和分辨率。 |
| `2b:70–88` 把 Zenodo WTD 称为 1 km，并用 5×5 窗口生成 `_c01`。发布者标明该产品是 **5 角分**。 | 原生网格在赤道约 9 km，5×5 横跨约 **0.417°、46 km**。这会改变对水文贡献尺度的解释。 | 保留原生 WTD 作粗尺度协变量，使用权威网格边界做面积叠加，同时提取产品自带的模型间不确定度。 |
| `3:78、118、186–203` 实际使用 Terrarium z8。32 个采样点都放在像元两边界之间，再裁掉四边。WorldCover 在 `overview_level=4` 上分类后插值。 | DEM 的所谓 halo 占用了像元内部，采样位置与 30 个输出中心不精确一致。分类 overview 插值也不等价于原生 10 m 面积分数。CNN 忽略已保存的 `has_dem/has_wc`，零值兼有真实地形/地类与缺测两种含义。 | 用统一目标像素中心加真实外侧 halo；原生地类 one-hot 后做面积汇总；输入有效率和 mask；找不到 cell key 直接报错，取消默取第 0 个 patch。 |
| `2b:309–312` 用 `old != new` 判断变化；`4:132–139` 用 1、7 月外推全年降水，按全表中位数猜 PET 单位；`3:201` 定义曲率代理为 `z−blur(z)`，`4:179` 却取其负部构造扩散侵蚀。 | `NaN != NaN` 也会生成土地变化；季风区可能产生系统性降水误差；按该符号约定，局部洼点会获得更高的“扩散侵蚀”项。这些错误会直接进入四因子解释。 | 土地变化要求两期均有效；按产品元数据转换单位、按 12 月聚合；用合成山脊、洼地、平面三个数组做曲率和侵蚀符号测试。 |

代码与数据源见 [OLM 提取](<archive/global_stage10/stage10_2b_backfill_soil200.py:125>)、[DEM 采样](<archive/global_stage10/stage10_3_extract_01deg_2d_patches.py:185>)、[气候与侵蚀公式](<archive/global_stage10/stage10_4_build_master_and_physics.py:121>)、[WTD 产品说明](https://zenodo.org/records/7538161)。

### 5. TabM 和 PatchCNN 优化的是点级稳健损失，交付要求的是两个尺度的条件均值

目前是随机打散剖面、标准化目标、逐点 Huber，再加 `0.25 ×` 辅助 Huber。像元 ID 没进入 loss，早停只看点 R²。`S_has_E` 二元状态也走连续 Huber。扩样 PatchResNet 对主任务施加 `0.45` 的 extra 权重，辅助损失却没有对应权重。A、S 从不同 epoch 分别加载，再由不同融合权重组合；即使共享 backbone，最终一对输出也没有顺序保证。ApMoE 的 A 输出另有一半固定来自全局线性头，不能据模型名宣称已经解决 A/S 一致性。[PatchCNN 损失和选模](<archive/global_stage10/stage10_5_patch_cnn_and_tabm_mtl.py:500>) · [TabM 损失和分开取权重](<archive/global_stage10/stage10_5b_teacher_and_advanced_deep.py:286>) · [ApMoE 实际公式](<archive/global_stage10/stage10_5d_apmoe_and_resnet_teacher.py:121>)

数值缩放确实按训练 mask 拟合，这部分应保留。损失信息的是缺失率只有在 `1%–95%` 内才留标志、类别只留频数 ≥40 的前 12 类、其余变成同一个全零向量，以及对连续量、one-hot、缺失标志统一加高斯扰动。`2b` 标作类别的 `olm_sol_grtgroup_250m、olm_hilda_*、olm_ecotap_litho_250m` 等以浮点保存，应核对运行时 `explicit_cats`，防止任意编码大小被解释为地学顺序。优先做训练折词表、独立 `MISSING/OTHER/UNSEEN`、分数据源缺失标志，噪声仅作用于连续量；固定网络和随机种子检验。[TabM 预处理](<archive/global_stage10/stage10_5b_teacher_and_advanced_deep.py:160>) · [类别声明](<archive/global_stage10/stage10_4_build_master_and_physics.py:318>)

### 6. 亚洲的 64.24% 和 S 单模型胜融合，都有明确的统计机制

第 7 步定义了 `FAMILIES`，实际筛选没有使用它。程序先按全 val 的排名和 Gap 选专家，再用全 val 得到 simplex、筛保留专家、计算 gate 锚点 `alpha0`，然后才在同一 val 的五折上选 `gamma`。每个验证折已经参与过专家选择和锚点拟合。`5c` 的区域专家此前也已经用对应区域 val 做早停。重复使用验证标签，足以使区域权重在小样本中显得比实际更确定。[专家筛选](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:308>) · [全 val 锚点进入折内](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:350>) · [区域专家早停](<archive/global_stage10/stage10_5c_regional_tabm_gpu.py:171>)

`64.24%` 是 **A、亚洲 441 个测试点上 `CB_D5_T4Teacher` 的平均门控权重**，不是每点固定权重，也不是亚洲 val 样本数。亚洲 A 从 GlobalRK 的 `0.1496 / 0.3713` 降到 RegionRK 的 `0.1352 / 0.3362`。S 的权重在各洲几乎不变。另一个容易误读之处是权重 CSV 导出的是 **gate** 的平均概率，没有导出原始 `CleanGlobalSimplex` 系数，不能用这张表精确解释后者的每一份损失。S simplex 在 val 拟合点 MSE，又向均匀权重收缩；面对相关专家、地区组成变化和有限样本，其 test 比 TabM 低 `0.0006` 完全可能。现有 CI 没包含 **S simplex 对 TabM** 的配对检验，这个差距的显著性未知。[权重导出](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:380>) · :codex-file-citation{path="archive/global_stage10/results/stage10_region_adaptive_weights.csv" artifact_kind="workbook" purpose="source"}。

### 7. 当前 RK 检验的是训练拟合残差的核平滑。S 四位小数无变化，不能据此判定 S 无空间结构

`7:162–207` 取 `y_train−p_train`，其中多数基学习器的 `p_train` 为拟合内预测；取最近 32 个邻居后才过滤距离，再以 \(\exp[-(d/b)^p]\) 加权并向零收缩。密集区的前 32 个邻居可能都不合格，虽然第 33 个以后存在合格 donor。代码门槛为 **24.95 km**，且未拟合残差变差函数或求解克里金方程。S 的结果只证明该配置在榜单精度下没有可见增益；没有远端 `cfg` 日志，不能宣称确切选中了 `alpha=0`。[残差、邻居和旁路条件](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:162>)

复验应先用严格空间 OOF 残差，按 **25–50、50–100、100–250、250–800 km** 输出配对数、独立空间块数、残差相关和区间。先排除 `<25.00 km`、同站和同块，再在合格者中取邻。把每洲邻居覆盖、有效邻居数、校正幅度、收缩系数和每折 \(\Delta\)MSE 保存下来。只有 25 km 以外仍有可重复的相关，才值得拟合协方差模型。A 现有 RK 增量也只有 `+0.0016 pt / +0.0031 TRUE`，优先级低于标签与尺度。

### 8. `TRUE` 是有条件的噪声校正估计，现有 bootstrap 又改变了这个估计的定义

令 \(w_c=n_c/N\)，\(V=\sum w_c(\bar y_c-\bar y)^2\)，\(M=\sum w_c(\bar p_c-\bar y_c)^2\)，\(W=\sum w_c\hat\sigma_w^2/n_c\)。代码计算

\[
R^2_{\mathrm{raw}}=1-M/V,\qquad
R^2_{\mathrm{TRUE}}=1-\frac{\max(0,M-W)}{V-W}.
\]

这里的 \(\bar p_c\) 是**调查点位置上的预测均值**。只有采样机制、独立性和方差假设适当时，才能把该估计解释为潜在像元均值精度。预测与观测在相同样点求均值，若模型能解释格内坡位变化，均值误差中的抽样方差涉及 \(\operatorname{Var}(Y-\hat Y\mid c)\)，直接减完整的 \(\operatorname{Var}(Y\mid c)/n_c\) 可能过度校正。同一冻结基准有 **2,691/4,593 = 58.6%** 的格只有一个观测，校正高度依赖多点格向单点格迁移的假设。[指标实现](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:92>) · [冻结测试像元密度](<archive/global_stage9/results/stage9_subgroup_precision_audit.csv>)

bootstrap 的问题更直接。抽中同一 component 两次后，代码复制所有行，随后仍按原 `cell01` 聚合，会把两份重复块当成一个采样数翻倍的格，改变 \(n_c\)、格数、格内自由度和 \(W\)。而且点级做了 2,500 次，`TRUE` 只做前 **500** 次。A 的 GlobalRK 对 B0 原表 TRUE 差为 `0.1079`，bootstrap 均值为 `0.0898`；S 对应为 `0.1929` 和 `0.1610`。非线性本身也能造成均值偏移，不能把全部差值归给这个 bug，但当前实现确实合并了独立的重抽副本。修法是先确认每格隶属一个重抽块，以 `(draw_id,cell01)` 标识副本，或按块重抽可加的格级充分统计量；每次重算完整指标。同步输出 raw、原协议 TRUE、等格权、`n≥2/3/5` 和格内样点拆半复验。冻结官方分数继续按原协议报告。[bootstrap 实现](<archive/global_stage10/stage10_7_region_adaptive_gating_and_audit.py:499>)

## 三、离 0.65 和 0.45 究竟有多远

在**同一批样点、同一权重、同一噪声修正、未触及截顶**时，\(\mathrm{TRUE}=\mathrm{raw}\,V/(V-W)\)。因此可以直接从公布的两个分数反算目标所需的 raw，不需要猜“深度学习还能提升几个点”。

| 目标 | 当前 → 目标 | 实际需要的改进 | 判断 |
|---|---|---|---|
| A · 0.1° TRUE | 0.5371 → 0.6500 | raw 约 **0.3738 → 0.4524**，原始格均 MSE 降 **12.5%** | 大幅度。主要机会在全球覆盖一致的地形/管理历史、A 标签质量与格均训练。现有融合收益远小于目标。 |
| S · 0.1° TRUE | 0.6343 → 0.6500 | raw 约 **0.4562 → 0.4675**，原始格均 MSE 降 **2.1%** | 最现实。双尺度损失或减少区域系统偏差都值得尝试，但单次超过 0.65 仍需配对区间。 |
| A · 全球 ptR² | 0.3019 → 0.4500 | 点 MSE 降 **21.2%**，RMSE 约 **10.56 → 9.37 cm** | 很难。靠调门控或增加 TabM 宽度没有实证依据。要显著改进坡位、耕作扰动和边界标注。 |
| S · 全球 ptR² | 0.3802 → 0.4500 | 点 MSE 降 **11.3%**，RMSE 约 **46.35 → 43.66 cm** | 有挑战。最有希望来自确认边界、挖深协议、母质/排水和跨洲偏差。100 m 子集不能替代全球目标。 |

点预测的理论上限取决于推理时可用的 \(X\)，即 \(R_{\max}^2=\operatorname{Var}(\mathbb E[Y\mid X])/\operatorname{Var}(Y)\)。Stage 9 的 A 变差函数代码只取每个点的最近邻，互为近邻还可能重复计数。其 `<100 m`、`1–2 km`、`2–5 km` 三档对应的经验上限分别为 `0.8881、0.4639、0.5184`。1–2 km 半方差包含可由地形、管理、土地利用解释的真实空间差异，还包含协议与定位误差；它不能识别零距离的纯测量块金。格内 ANOVA 的 `0.5285` 同理。题述 S 的 `0.468/0.556` 在本地六份 Stage 10 结果中没有对应原表，我按给定值做敏感性计算。[最近邻计算](<archive/global_stage9/stage9_5_final_audit_and_verify.py:96>) · [A 分距离实测](<archive/global_stage9/results/stage9_global_ceiling_decomposition.csv>)

如果暂把 1–2 km 数字当压力测试，A 距代理上限尚有 `0.1620`，达到 0.45 要吃掉其中 **91%**；S 还有 `0.0878`，要吃掉 **80%**。按格内 ANOVA 对应的点级代理，上述剩余空间约为 A `0.227`、S `0.176`。两种算法给出的空间差异如此大，已经说明不能给项目一个精确“理论余量”。应在 **train** 对同站复测、去重近邻、同调查协议/跨协议、原始目标/环境模型 OOF 残差分别拟合短程变差函数，用空间块给区间。**点级上限不能用来封顶格均 TRUE。**

全球分数还有地域组成问题。北美占测试点 `65.2%`，北美与非洲合占 `88.7%`。北美 S 的 GlobalRK `TRUE=0.7975`，非洲只有 `0.2049`；贝宁的 RegionRK 为 `−0.9191`，中国的 S TRUE 留空，大洋洲只有 18 点、5 格。应同时报全球官方权重、各洲 RMSE/偏差和有效格数。地区负 R² 既可能来自均值偏差，也可能来自该区标签方差小，要看 cm 尺度误差才能决定往哪里投数据。洲表有 GlobalRK 和 RegionRK，国家表只取 RegionRK。区域数据来自 :codex-file-citation{path="archive/global_stage10/results/stage10_continent_dual_as.csv" artifact_kind="workbook" purpose="source"} 和 :codex-file-citation{path="archive/global_stage10/results/stage10_country_dual_as.csv" artifact_kind="workbook" purpose="source"}。

## 四、Round 1，按 ROI 排序的五个实验

**共同评测约定。** 冻结 `41,630 = 26,675 / 5,578 / 9,377` 个 profile、测试 4,593 格及其原标签，所有新产物写独立目录。开发只在 26,675 个 train 上做五个空间外折，内部早停、特征选择、教师、校准、融合和 SR 均看不到外折标签；extra 对外折与冻结 val/test 均做精确 25 km 排除。固定方案后用 5,578 个 val 一次确认，再统一解封 test。历史 test 已被多代脚本逐模型打印，今后这套 test 可作固定复验，新的前瞻泛化主张另需独立地理样本。每次保留规定的全部指标，另加 train-OOF R²、逐块配对预测、物理违约率、有效格数和分洲偏差。严格特征来源审计后的基线可能低于历史榜单，这一落差要单独披露。

下表是**对各自同折、同特征权限对照的绝对 R² 增量工作假设**，用于安排 5090 算力。它们未经试验、可以为负、不能相加。每格依次为 `ΔptR² / ΔTRUE`。

| 优先级 | 可独立运行的改动 | A 预期 | S 预期 |
|---|---|---|---|
| **1** | 在复现的干净 TabM 上加入完整像元批和格均损失。固定网络、种子、标签，比较点 Huber、点 MSE、点+格均 MSE。 | `−0.003～+0.006 / +0.003～+0.020` | `−0.003～+0.005 / +0.003～+0.018` |
| **2** | 原始 WoSIS/KSSL 层序生成训练 sidecar，区分确认边界、区间、右删失、人工截顶、不可判定。比较同架构的原损失、删失辅助头、联合有序头。 | `−0.005～+0.010 / −0.005～+0.015` | `−0.010～+0.020 / −0.010～+0.025` |
| **3** | 修正采样支持尺度，优先原生 CopDEM-90、WorldCover、有效率和真实面积分数。先加到表格模型，再测试点中心细 patch 与整格粗 patch 双分支。 | `0～+0.015 / 0～+0.025` | `−0.003～+0.012 / 0～+0.020` |
| **4** | 在相同列、相同架构下拆开扩样、协议校准和教师效应。干净 Extra 教师首先只吃外生地图；高覆盖全特征保留给 benchmark 学生。 | `−0.008～+0.012 / −0.010～+0.020` | `−0.006～+0.015 / −0.008～+0.022` |
| **5** | 用严格 OOF 重建小型融合，与单 TabM、均匀平均和无 RK 并列对照；只有折外残差在 ≥25 km 仍相关才加入空间校正。 | `−0.004～+0.005 / −0.006～+0.008` | `−0.003～+0.004 / −0.004～+0.007` |

**1．双尺度损失直接对齐交付指标。** 对每个目标 \(t\) 用训练折标准差 \(s_t\) 归一化，按完整 `cell01` 打包，格均只用该目标有效标签。以 \(e_{it}=\hat y_{it}-y_{it}\) 定义

\[
L_t=(1-\lambda)\frac{\sum_i e_{it}^{2}}{N_t s_t^2}
+\lambda\frac{\sum_c n_{ct}\bar e_{ct}^{\,2}}{N_t s_t^2}.
\]

用 `torch.unique(..., return_inverse=True)` 和 `scatter_add` 即可实现。先试 \(\lambda=0,0.2,0.5\)；大格拆 microbatch 时保留完整格和再求均值。若采样器对格不等概率抽样，按入样概率修正。以点和格均的 Pareto 关系选一个共同 checkpoint。单点格的两项完全相同，必须单列多点格增益。固定数据上 TRUE 对 raw 单调，训练不需要减测试噪声项。

**2．把科学深度与冻结评分目标分别建模。** sidecar 最少保存 `profile_id, target, lower, upper, status, datum, confidence`。连续 A/E/B 后出现清楚的 C/R 接触可作确认；末层仍为 A/E/B、且没有结束边界证据，可作右删失候选；过渡层或间隙只在上下界有证据时作区间；含糊记录进入未知组。按源、洲、末层、终止深度统计，由分层人工复核估计误判率。对潜在深度分布 \(F_\theta\) 使用

\[
\ell_{\rm exact}=-\log f_\theta(d),\quad
\ell_{\rm right}=-\log[1-F_\theta(L)],\quad
\ell_{\rm interval}=-\log[F_\theta(U)-F_\theta(L)].
\]

可先实现离散深度 hazard 或 log-normal AFT，尾部用稳定的 log-survival。对参考面一致的潜在目标设 \(A^*=\mathrm{softplus}(a)\)、\(S^*=A^*+\mathrm{softplus}(b)\)，并报告约束前后违约率和改了多少 cm。冻结 `S_solum_cm` 保留原始观测头、原始标签、原始评分；另在确认有下界以下接触证据的剖面评估潜在深度头。挖坑深度可能与土况有关，应分协议做信息性删失敏感性分析。实际坑深、`status`、`has_ap` 均只作训练监督或审计。仓库已有严格按空间折、用上下界训练 AFT 的代码可复用。[现有 AFT 实现](<archive/scripts/stage1_features.py:385>)

**3．先证实新像素有增益，再付 CNN 成本。** 用 `copernicus-dem-90m` 提取 90/270/810 m 支持尺度的相对高程、坡度、曲率、TPI，以及固定 0.1° 内分位数。CopDEM 是数字表面模型，林区的坡度和微地形解释要检查冠层影响。WorldCover 原生分类统计组成、地类边界长度及 `crop×slope` 条件分布。气候和地表覆盖按固定地图时期定义，统一记录 `CRS/scale/offset/nodata/epoch`。在相同 TabM 上做“原特征／修正统计／修正统计+双分支 CNN”三级比较。训练时可用定位误差分层检验多尺度鲁棒性；部署始终只给坐标和地图输入。[CopDEM 官方产品](https://registry.opendata.aws/copernicus-dem/) · [WorldCover 官方数据](https://esa-worldcover.org/en/data-access)

**4．把 extra 的价值测干净。** 固定共同列 \(X_s\)，做 `bench only`、`bench+extra 原标签`、`bench+extra 经协议核验标签` 三组；再固定 bench 行做 `X_s` 对 `X_full`，便可分开数据量和特征损失。最后在 `X_full` 学生上比较无教师、仅外生特征教师、严格嵌套 CNN 教师。折内估计来源权重，报告有效样本量 \(ESS=(\sum w)^2/\sum w^2\)。优先按末层语义和采样环境匹配，再试分布校准；直接把整个洲的 S 深度分布拉向 benchmark，可能抹掉真正的成土差异。

**5．让复杂融合凭折外误差赢。** 控制在 3–4 个预测误差有差异的专家，所有专家选择、标准化和 simplex 锚点都在训练内折重新拟合；S 设单 TabM 为预注册对照。输出每折权重、专家残差相关矩阵和成对 \(\Delta\)MSE。区域权重按独立空间块数向全局收缩，样本不足时使用全局权重。为 S 单 TabM 对 simplex、A 对 Stage 9、raw 和 TRUE 都计算配对块区间。5090 上先以单种子筛实现错误，正式比较用相同三种子和相同预算；增益小于种子波动时优先保留简单模型。

## 五、温度、降水、土地利用、侵蚀的统计归因

**四个因子中，侵蚀的定义决定整个分析有没有意义。** 现有 `phys_E_water_pt` 已显式使用降水幂、坡度幂和受作物/植被影响的保护项。若把它与降水、耕地占比一同输入，再让 SHAP 分配“独立侵蚀贡献”，分出来的份额会随编码和代理列改变。外部 GloSEM 可作水蚀模型估计的另一版本，它自身也使用 R、K、LS、C 等成分；它提供独立实现，不能自动提供统计上独立的侵蚀观测。[当前侵蚀公式](<archive/global_stage10/stage10_4_build_master_and_physics.py:179>) · [JRC GloSEM 数据与组成](https://esdac.jrc.ec.europa.eu/themes/global-soil-erosion)

**构造四个有血缘的特征组。** 温度 \(T\) 用校准单位后的气温常态、季节性与历史窗口；降水 \(P\) 用 12 月合成年量、季节性和极端指标；土地利用 \(L\) 用同一时期的耕地、草地、林地组成与 HILDA/LUH2 历史变化；侵蚀 \(E\) 分开登记地形侵蚀潜势、外部水蚀估计及其时期。将每个手工交互、输入栅格、CNN 通道、教师标注祖先组。模型中同时含地图土类/土壤属性时，预先定义两套控制变量 \(C\)：一套仅含岩性、母质、地形、地理背景等；另一套加入土类和土壤图先验。土类可能是气候和土地利用长期作用的结果，第二套回答的是“已知土类后还能增加多少预测信息”。

| 方法 | 应回答的问题 | 本项目中的做法 |
|---|---|---|
| **空间外折 LOFO 重训** | 去掉某组后，模型还能从其他因子补回多少？ | 四组只有 **16 个子集**，全部训练。每个子集使用相同外折、样本、随机种子和调参预算。从原始允许输入重建派生量与教师，避免删掉降水列却留下含降水的教师。 |
| **空间分块条件置换** | 对已拟合模型，在其他因子和背景相近时，该组还有多少独特信息？ | 用训练折拟合 \(X_j\mid X_{-j},C\)，在相似气候区/母质和空间块间交换整组残差或抽条件副本；保持块内空间结构，重算后代特征。对照无条件整块置换，记录共同支持、替换距离和无可交换块比例。 |
| **TreeSHAP** | 树代理在代表性样点上如何分配预测值？ | 仅解释经过精度验证的树模型，按特征家族汇总；训练折背景按洲和环境分层。并排检查不同特征依赖设定。结果不能直接转述为 TabM 的贡献或自然因果效应。[TreeExplainer 官方文档](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html) |
| **1D/2D ALE** | 在资料支持范围内，预测随某因子怎样变化、在哪些条件下改变方向？ | 在空间外折的真实分布上做 1D 主效应、2D `T×P、L×E、P×E`，每个分箱标出剖面数和独立块数。改动原始因子时重算派生物；土地组成用“草地转耕地”等保持总和的替代路径。无支持格留白，用空间块 bootstrap 给曲线带。[ALE 原论文](https://doi.org/10.1111/rssb.12377) |

对每个目标、每个尺度定义 \(v(J)\) 为同一外折样本上的预测表现，推荐用负 MSE 计算后统一换算 ΔR²。完整模型中第 \(j\) 组的独有预测增量为 \(v(F)-v(F\setminus j)\)，四组联合增量为 \(v(F)-v(\varnothing)\)。用 16 个子集计算精确四组 Shapley 值可分配共享增益；再报告二阶差分 \(v(J+j+k)-v(J+j)-v(J+k)+v(J)\) 描述互补或冗余。**LOFO、共享分配、联合增益是三个不同的数，不应强迫四个 LOFO 相加为 100%。**

趋势以 cm 报告，例如“在相近母质和湿度条件下，把耕地比例从 20% 增至 40%，并等量减少草地，A 预测变化多少”。分别给点级、样点格均和可获取时的面积格均结果。对剖面年代缺失或晚于采样的土地利用资料做年代敏感性分析。现有六份结果没有这些重训或空间外折响应曲线，无法据此断言全球升温必然使 A 变薄、降水必然使 S 加深。

## 六、符号回归可以做，适合承担两个可分别淘汰的任务

### 路径 A．发现有条件、可复验的解析关系

**主分析放在 0.1°，点级做跨尺度复验。** 用 train 内有重复观测的像元发现公式，同时报告其地理覆盖；单点格保留在独立评分和分层敏感性分析中。格均模型区分“调查点均值”和面积均值，权重使用训练折估计的格均误差方差，设置上限防止高密度调查主导。做 `n≥2`、`n≥3`、等格权和官方 \(n_c\) 权重敏感性分析。研究潜在 S 时，只对有足够边界证据的目标或删失似然建模；用冻结格均训练得到的公式应明确标作**记录深度公式**。

**去混杂要对候选非线性项本身做。** 设 \(X=(T,P,L,E)\)，\(C\) 为预设控制集。直接将 \(Y-\hat{\mathbb E}[Y|C]\) 对原始 \(X\) 做 SR，仍可能学到地理代理；分别残差化四个原始变量后再取乘积，也不等价于对交互项残差化。一个可编码的方案是先在发现子折用 SR 提议少量可读基函数 \(\phi_k(X)\)，在独立空间折得到

\[
\tilde y=y-\widehat{\mathbb E}[Y\mid C],\quad
\tilde\phi_k=\phi_k(X)-\widehat{\mathbb E}[\phi_k(X)\mid C],\quad
\hat\beta=\arg\min_\beta\sum_i w_i(\tilde y_i-\tilde\phi_i^\top\beta)^2.
\]

联合拟合交互项，报告残差设计矩阵条件数、各项剩余方差和跨折系数。若侵蚀项在给定降水、土地利用和地形后几乎没有剩余变化，结论就是**独立侵蚀效应不可识别**。可替代地，固定候选公式形状 \(g\)，检验 \(g(X)-\widehat{\mathbb E}[g(X)\mid C]\) 对外折残差的解释力。搜索、估计和最终评估必须空间隔离。这个设计给出有条件的预测关系，因果解释仍需要额外的识别假设。[DML 原论文](https://arxiv.org/abs/1608.00060)

**搜索空间要小到能被证伪。** 先将量纲显式固定，例如 \(T_K/T_0,\ P/P_0,\ E/E_0\)，土地比例限定在 \([0,1]\)，厚度输出带 cm 尺度系数。首轮用 `+、−、×、受限除法、log1p、sqrt`，最多两阶交互；Arrhenius 型温度项作为有明确参考温度的预定义候选。限制分母离零距离、log 定义域和表达式深度。可用 `maxsize=15`、至多 4 个自由常数，从误差–复杂度 Pareto 前沿按外折 **one-standard-error** 规则选最短式。用相同样本与线性模型、GAM、预定义物理式、只含 \(C\) 的模型比较，跨洲留出检验公式方向和适用域。空间块置乱目标后重跑**完整搜索**，量化搜索本身制造漂亮公式的概率。[PySR 原论文](https://arxiv.org/abs/2305.01582)

### 路径 B．检验符号特征能否提升主模型

给每个外折独立完成公式搜索、常数拟合和选择，生成该外折的 `sr_A`、`sr_S` 或少量稳定的物理项；下游训练数据同样必须由内层交叉拟合生成。并排跑 **相同 TabM 原模型、TabM+SR、TabM+相同数量的预定义物理项**，固定种子、预算和列权限。SR 回灌新增的是一种函数表示，并未新增观测信息。验收看配对 Δpt、Δraw、ΔTRUE、Gap、地区偏差以及公式跨折稳定性。解析关系能复现而回灌无增益，可以作为科学结果保留；回灌有效但公式跨洲不稳定，则只作为预测特征报告。

**第一笔 GPU 算力应投给两个成对实验：S 跑“干净 TabM 点损失 vs 同模型点+完整格均损失”，A 跑“同权限、同空间折的 Stage 9 级对照 vs Stage 10”。** 前者只需找回约 `0.0113` 的 raw wR² 就能触及 S 的 0.65；后者能判断 A 接下来究竟值得增加模型复杂度，还是必须把资源转向原始层序、土地管理历史和真实的细尺度地形。