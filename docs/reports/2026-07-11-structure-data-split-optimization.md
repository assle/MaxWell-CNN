# 结构侧 / 数据侧优化与切分策略调研（2026-07-11）

## 目的

用户判断**训练侧调参已接近收益上限**（与 ADR-0016 实施状态结论一致：100ep+cosine 后
median 不改善、best_ep 卡末轮）。本报告针对三个问题，对照**一手来源**（论文正文/摘要 +
项目源码/报告）给出可落地结论：

1. 结构侧（模型架构）下一步优化方向。
2. 数据侧（数据生成/采样/目标）下一步优化方向。
3. 当前"内插训练 + 外推测试"的 `parameter_held_out` 切分是否合理，是否应换。

## 一手来源

- 论文（本 session 新检索，区别于 `2026-07-08-pinn-em-training-methods-survey.md` 的 7 篇）：
  - arXiv:2203.01248 **WaveY-Net**（Chen et al., 2021, Stanford）- 全文已读（`paper-search read arxiv 2203.01248`）。
  - `10.1038/s41524-020-00431-2` **Active learning of deep surrogates for PDEs: metasurface design**（So & Bhatt, 2020）- 摘要。
  - `10.1109/LMWT.2026.3674347` **Rapid Full-Wave Training-Data Synthesis for Deep-Learning Surrogates**（Chenna et al., 2026）- 摘要。
- 项目源码/报告：`src/maxwell_train/{models/unet.py,input_channels.py,physics.py,splits.py}`、
  `docs/adr/{0015,0016}-*.md`、`docs/reports/{2026-07-09-optimization-directions,2026-07-10-p90-tail-diagnosis,2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation}.md`、
  `configs/lens_sweep_v2.yaml`。

## 当前状态（canonical baseline，ADR-0016 / issue #28）

- 数据：`lens_sweep_v2.h5`，1560 case = 20 口径(3.0–4.2μm) × 3 波长(0.95/1.25/1.55μm) × 26 角度 × **1 介电常数(2.4964)**。
- 角度：0–55° step 2.5°（23 训练角）+ {60,65,70}°（3 测试角）。
- 切分：`parameter_held_out`，test = 角度≥60°（外推），val = <60° 内随机 10%（用于 checkpoint 选择）。
- 模型：U-Net，in 10 / out 6（散射场 Hx/Hy/Ez 实虚），base 32，depth 4。
- 目标：散射场（`total − β·incident_prior`，β 逐 case 最小二乘标定，ADR-0015）。
- 损失：散射场 L2 + masked Maxwell curl 残差（λ=1e-4，在重构总场上算）。
- 结果（3-seed 100ep cosine）：**val median 0.044 / test median 0.417±0.028 / test p90 0.648±0.057**。
- 失效：top-10% 最差 case 跨 seed **全部为 70°**（55→70° 跨 15° 外推）；60°/65° p90<0.5 良好。

> 来源：ADR-0016 实施状态表、`docs/reports/2026-07-10-p90-tail-diagnosis.md`、`splits.py`、`configs/lens_sweep_v2.yaml`。

---

## 一、结构侧优化方向（非训练）

### S1（首选）｜部分场预测 + Maxwell 离散推导（WaveY-Net 式）

**这是本报告与既有 `optimization-directions.md` 的主要新发现。** 既有报告把 WaveY-Net 仅
当作"被 PIC2O 批评的旧路线"，未提取其**结构机制**。

**WaveY-Net 机制（全文核验）**：U-Net 输入折射率图，输出**仅 Hy 的实/虚 2 通道**；Ex、Ez
由 **Yee 网格离散 Ampere 定律**直接推导（非预测）：

```
(Hy[i,k] − Hy[i,k−1])/Δz = −iω ε_x  Ex      # 推导 Ex
(Hy[i,k] − Hy[i−1,k])/Δx =  iω ε_z  Ez      # 推导 Ez
```

关键：**每个电场分量用各自的 ε 剖面**（Yee 交错网格，分量位于像素边界），以严谨处理介质
界面跳变。Maxwell 损失不再惩罚"预测场间 curl 不一致"（因 E 是推导出来的，curl 恒等满足），
而是**预测场自身的离散波方程残差**（Hy 与最近邻的关系）。
> 来源：arXiv:2203.01248 正文 §III.A，式(1)(2)(3)(4)，`paper-search read arxiv 2203.01248`。

**对 MaxWell-CNN 的直接映射**：你的 TMz（Ez, Hx, Hy）与 WaveY-Net 的 TM（Hy, Ex, Ez）是
对偶——它预测**离面标量 H**，你应预测**离面标量 Ez**（2 实通道，而非 6），由 **Faraday** 推导 Hx/Hy：

```
Hx = (1/iω) · ∂Ez/∂y          # 当前 physics.py Faraday(x): ∂Ez/∂y = iω Hx
Hy = −(1/iω) · ∂Ez/∂x         # 当前 physics.py Faraday(y): −∂Ez/∂x = iω Hy
```

> 来源：`src/maxwell_train/physics.py` 注释的 Faraday/Ampere 三式。

**收益**：
1. 输出 6→2 通道，预测负担与谱偏置面减 2/3；Ez 是离面标量、在 TMz 中是"主"分量（入射波 Ez
   非零，Hx/Hy 完全由它决定于无源区）。
2. Faraday 关系**恒等满足**（推导而非惩罚），消除"预测场间不一致"这一误差源——这正是当前
   curl 残差想压却压不掉的东西。
3. Maxwell 损失退化为 Ez 的**波方程残差**（Ampere 一致性：`∂Hy/∂x − ∂Hx/dy + iωε Ez ≈ 0`），
   约束更聚焦。

**风险与配套**：
- 推导用差分，在透镜界面**放大误差**。WaveY-Net 用 Yee 交错网格 + 分量级 ε 解决；你当前
  `physics.py` 用 collocated 中心差分。**S1 必须配套 Yee 交错 + ε-aware 差分**（与 S3 同源）。
- 散射场目标下：预测散射 Ez、推导散射 H，再加重构入射得总场 H。需保证入射场先验的 Hx/Hy
  也用同一 Faraday 离散（`input_channels.py:incident_field_prior` 已用解析 `sinθ·Ez`、
  `−cosθ·Ez`，一致性可达成）。
- **诚实限定**：WaveY-Net 是正常入射（无角度外推）、周期结构。S1 改善的是"场分量一致性 +
  输出维度"，**不直接解决 70° 外推**（外推是数据问题，见第三节）。

**工作量**：中（新增 Yee 推导层 + 改 head 输出 + 改损失目标）。**文献支撑：强（全文核验）。**

### S2｜复值 U-Net（CReLU）

6 实通道 → 3 复通道（复 Conv2d + CReLU）。复值网络对相位/波动更高效，参数更省。
> 来源：arXiv:2411.18733 正文（既有 survey 已核验）；`optimization-directions.md` P2。

**与 S1 协同**：S1 后输出仅 Ez，复值化即 1 复通道，最简。**工作量中。**

### S3｜ε-aware / 介质感知卷积（物理烘焙进架构）

PIC2O-Sim 把 Maxwell 物理烘焙进**架构**（permittivity-aware dynamic conv + 因果感受野）而非
残差损失，并明确把"U-Net+Maxwell 残差"列为旧路线。
> 来源：arXiv:2406.17810 正文（既有 survey 核验）；`optimization-directions.md` P3。

**与 S1 协同**：S1 的 Yee 推导本就需要分量级 ε；把 ε 条件化进卷积权重是同一思想的延伸。
**注意**：PIC2O 是时域自回归，"因果感受野"不迁移到你的稳态频域；但 ε-aware dynamic conv 可迁移。
**工作量中高。**

### S4｜FNO 谱骨干（可选，远期）

全局谱卷积对波动场归纳偏置更好、频域全局耦合适配稳态场。
> 来源：arXiv:2302.01934 摘要级；`optimization-directions.md` P4。

**诚实限定**：**无文献证据 FNO 解决入射角外推**（最接近的 2411.18733 泛化的是频率）。
应定位为"更好波动归纳偏置 + 数据效率"，非"解 70° 外推"。且你 [122,202] 非方网格需适配。
**建议 S1/S2/S3 验证后再议。**

### S5｜角度解析条件化（轻量结构）

入射场先验已把角度依赖解析编码进输入（`input_channels.py` 的 sin/cos + incident prior）。
可让网络显式预测对解析先验的**乘性/残差修正**而非完整散射场，强制角度平滑性。属 S1 的
配套思路，工作量小。

---

## 二、数据侧优化方向（非训练）

### D1（首选数据侧）｜主动学习采样替代均匀角度扫描

**当前**：角度 0–55° 等距 step 2.5° 均匀采样。
> 来源：`configs/lens_sweep_v2.yaml`。

**Active learning of deep surrogates**：主动学习算法把 NN 代理所需仿真数**降低一个量级以上**
（vs 均匀随机），代理评估比直接求解快两个量级。原论文针对光子表面器件的设计变量采样。
> 来源：`10.1038/s41524-020-00431-2` 摘要。

**对 MaxWell-CNN**：把均匀角度扫描换成 acquisition-function 驱动的迭代采样——先小批量训练，
选**当前代理最不确定 / 误差最高**的 (角度, 口径, 波长) 组合追加仿真。这能在相同仿真预算下
把信息密度最高的样本喂给模型，尤其利外推边界附近。

**与既有 P5 的区别**：既有 P5 引 2411.18733（频率主动学习，可迁移思路）；本报告补充了**直接
做光子器件设计变量主动学习**的一手来源，支撑更强。
**工作量：小到中（改采样策略 + 增量生成接口）。**

### D2｜外推边界附近加密 + 重新定义外推跨度

70° 失效根因是 55→70° 跨 15° 无训练数据。两条路：

- **保 70° test、在 56–59° 加密**：缩小 55→60° 外推第一步。但 issue #27 明确"不缩外推跨度
  以保可比"——若保此约束，只能在 <60° 侧加密，对 60° 第一步外推帮助有限。
- **重新定义外推边界**：若放宽可比性约束，把 test 改为更近的外推点（如 train 含 0–62.5°、
  test 65/70°，第一步外推 2.5°）。这本质是把"硬外推"降级为"近外推"。

> 来源：`docs/reports/2026-07-10-p90-tail-diagnosis.md`（70° 跨 15° 是最远外推点）。

**诚实限定**：单纯加密 <60° 内插已被 v2 证实**不转化到外推**（v2 加密角度使 val 0.164→0.075，
但 test 反而恶化）。真正有效的是**在边界两侧都有数据**或**纳入大角度训练样本**（见 D3）。
> 来源：`docs/reports/2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation.md` 第 3.4 点。

### D3（关键决策）｜把大角度纳入训练：外推→内插

**这是对"是否换切分"的直接回应（详见第三节）。** 若 ≥60° 是真实使用需求，则**必须有 ≥60°
训练数据**——任何插值型 NN 都无法凭架构发明未见物理。把部分 60–70° case 放入训练，test 改为
该范围内的**内插留出**（如 train 含 60/70°、test 留 62.5/67.5°），把不可能的外推任务降为可解的
内插任务。

> 依据：v2 已证内插 val 0.044 极好、外推 0.42 极差——10× 鸿沟是分布外本质，非模型不足。
> `docs/reports/2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation.md`。

### D4｜β 标定的大角度修正（target 侧）

p90 诊断提示 70° 失效可能叠加 **β 标定在大角度的入射场先验偏差**（ADR-0015 可选第三步）。
当前 β 由全场三分量最小二乘拟合，大角度下入射场占比下降、β 拟合可能不稳，导致散射场
target 本身有偏。
> 来源：`docs/reports/2026-07-10-p90-tail-diagnosis.md` 归因段；ADR-0015。

**工作量小**，且是 S1 的前置（S1 预测散射 Ez，依赖 β 标定准确）。**应优先排查。**

### D5｜扩充介电常数维度

当前仅 1 个 ε_lens=2.4964，模型**零材料泛化**能力。加入多个 ε 值：(a) 让代理更实用（覆盖不同
介质），(b) 迫使/配合 S3 的 ε-aware 架构，(c) 增大数据多样性可能间接利外推。
> 来源：`configs/lens_sweep_v2.yaml`（`epsilon_lens: [2.4964]` 单值）。

**工作量中高**（需重新生成数据 + 调 sweep）。属远期。

### D6｜高效数据生成（PNGF）

Rapid Full-Wave Training-Data Synthesis 用 precomputed numerical Green's function (PNGF)
全波求解器做超快训练数据生成，配合 direct binary search 提升数据集质量。
> 来源：`10.1109/LMWT.2026.3674347` 摘要。

**对 MaxWell-CNN**：当前 PyMeep 单 case 仿真开销是数据侧硬约束。PNGF 思路（预计算背景
Green 函数、增量算不同结构）可大幅降低单位 case 成本，使 D1/D2/D3 的大数据量成为可能。
属工具侧投资，工作量高，但解锁 D1–D3 的数据预算。

---

## 三、切分策略：内插训练 + 外推测试是否合理？是否换？

### 结论先讲

**切分本身合理且诚实，但不该是唯一评价指标。** 建议不"换掉"外推测试，而是**补一个干净
内插 test 并把它设为主指标**，外推降为次要 stress test。同时正视：70° 纯外推对任何插值型 NN
都是不可能任务，是数据问题不是模型问题。

### 合理性分析

**合理之处**：
- `parameter_held_out`（角度≥60° 留 test）比纯随机切分**更诚实**——随机切分会把 60–70° case
  混进 train/val，高估泛化。按参数留出是测"真泛化"的金标准。
> 来源：`splits.py` docstring；CONTEXT.md `Parameter-held-out split` 词条。
- 它**确实揭示了内插/外推鸿沟**：val 0.044 vs test 0.42，10× 差距清晰可见。这正是它应起的作用。

**不合理之处**：
1. **外推是唯一 test，无干净内插对照**。val 虽 <60° 且 0.044，但用于 checkpoint 选择
   （乐观偏置），不是干净留出。你无法回答"模型在内插域的真实上限是多少"。
2. **val 选 checkpoint、test 是外推**：按内插表现选的 best checkpoint 未必是外推最优
   （consolidation 报告 best_ep 卡末轮 = 过拟合内插）。选择指标与评估目标错配。
3. **70° 外推对插值 NN 是不可能任务**。文献中**无主要代理论文把纯参数外推作唯一主指标**：
   - WaveY-Net：测**设计空间内插**（300B 配置遵循同一设计规则，无外推）。
   > 来源：arXiv:2203.01248 §II–III。
   - PIC2O-Sim：按**器件**切（20 train/5 test），器件类内插。
   > 来源：arXiv:2406.17810（既有 survey 表）。
   - Active learning surrogates：设计空间内插。
   - 2411.18733：泛化到未见**频率**——但靠**主动学习**把"外推"拉近内插，非靠架构硬外推。
   > 来源：arXiv:2411.18733（既有 survey + `optimization-directions.md` 更正）。
4. **v2 加密内插反令外推恶化**，证明内插改善与外推解耦——继续在 0–55° 内卷内插无益于外推。
> 来源：`2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation.md` 第 3.4 点。

### 建议（不"换"，而是"补 + 重定位"）

1. **补干净内插 test**：从**全角度范围**（含 ≥60°）随机留出 10–15% 作内插 test，**不参与选择**。
   报告内插 test + 外推 test **两组指标**。内插 test 回答"模型上限"，外推 test 回答"泛化边界"。
   （对应既有 P7，本报告强调其必要性而非可选。）
2. **内插 test 设为主指标**：与文献对齐（同业均报内插）。外推 test 保留为 stress test，**不作为
   唯一通过门槛**。
3. **若 ≥60° 是真实需求 → 走 D3**：把大角度纳入训练，test 改为大角度范围内的近外推/内插。
   纯外推到未见物理不是架构能解的。
4. **若 ≥60° 非硬需求 → 收敛外推跨度**：把 test 边界拉近（如 test 57.5/60°，第一步外推 2.5°），
   或直接报 0–55° 内插 test 为主。
5. **修正选择/评估错配**：若坚持外推 test，考虑用一个**含近边界 case 的小验证集**做选择
   （不碰 test），缓解"内插选、外推评"的错配。

### 一句话

切分没"错"，但它把一个**文献中无人单挑的硬外推任务**设成了唯一门槛，并因此把"模型其实不错
（内插 0.044）"掩盖成"模型不行（外推 0.42）"。补内插 test、重定位主指标，是对的方法学；
70° 外推要么用数据解决（D3），要么承认它是 stress test 而非主线。

---

## 四、优先级与建议路径

| 优先级 | 方向 | 类别 | 文献支撑 | 工作量 | 对 70° 外推 |
|---|---|---|---|---|---|
| **A0** | D4 β 标定大角度修正 | 数据/target | 项目诊断 | 小 | 排除 target 偏差（前置） |
| **A1** | 补内插 test + 重定位主指标（第三节） | 切分/度量 | 文献共识 | 小 | 度量前提 |
| **A2** | D3 大角度纳入训练（若 ≥60° 是需求） | 数据 | v2 诊断 | 中 | **最直接**（外推→内推） |
| **B1** | S1 部分场预测+Faraday 推导（WaveY-Net） | 结构 | 强（全文） | 中 | 间接（场一致性） |
| **B2** | D1 主动学习采样 | 数据 | 强（s41524） | 小中 | 间接（信息密度） |
| **B3** | S2 复值 U-Net（与 S1 协同） | 结构 | 强 | 中 | 间接 |
| **C1** | S3 ε-aware 卷积（与 S1 同源） | 结构 | 强（PIC2O） | 中高 | 间接（界面） |
| **C2** | D2 边界加密 / D6 PNGF 高效生成 | 数据 | 中/摘要 | 中高 | 间接（数据预算） |
| **D** | S4 FNO / D5 多 ε | 结构/数据 | 摘要级 | 中高 | 无直接证据 |

**建议路径**：
1. **先 A0**（β 标定排查，小成本，排除 target 侧混淆变量——S1 预测散射 Ez 强依赖它）。
2. **A1**（补内插 test）：没有它，A2/B1 是否真改善无法判定。
3. **决策分支**：
   - ≥60° 是硬需求 → **A2**（大角度纳入训练，把外推降为内插），配 **B2**（主动学习选大角度样本）。
   - ≥60° 非硬需求 → 内插 test 为主，外推降 stress test，转 **B1**（结构升级提内插上限）。
4. **B1 + B3**（部分场预测 + 复值）：结构侧最高 ROI，文献最强，与既有 scattered 目标兼容。
5. **C1** 视 B1 界面误差情况再上；**S4/D5** 远期。

**不要做的事**：在 0–55° 内继续加 epoch / 调 lambda / 加密内插角度——v2/#28 已证不转化到外推，
训练侧到顶（ADR-0016 根因结论）。

## 参考

- arXiv:2203.01248 WaveY-Net（Chen et al., 2021）- 全文核验：预测 Hy 2 通道、Yee Ampere 推导
  Ex/Ez、分量级 ε、Maxwell 损失=预测场波方程残差。
- `10.1038/s41524-020-00431-2` Active learning of deep surrogates（So & Bhatt, 2020）- 摘要：
  主动学习降仿真数 >10×。
- `10.1109/LMWT.2026.3674347` Rapid Full-Wave Training-Data Synthesis（Chenna et al., 2026）-
  摘要：PNGF 全波求解器超快训练数据生成。
- arXiv:2406.17810 PIC2O-Sim（既有 survey）- ε-aware dynamic conv、弃残差损失。
- arXiv:2411.18733 复值 DeepONet（既有 survey）- 复值架构、主动学习泛化未见频率。
- arXiv:2302.01934 FNO EM 散射（既有 survey）- FNO 数据效率。
- 项目：ADR-0015/0016、`splits.py`、`physics.py`、`input_channels.py`、`configs/lens_sweep_v2.yaml`、
  `docs/reports/2026-07-{09-optimization-directions,10-p90-tail-diagnosis,10-scattered-masked-1e-4-v2-3seed-consolidation}.md`。

检索方式：`paper-search` CLI（arXiv + OpenAlex；Semantic Scholar 无 API key 被 429 限流）。
全文：WaveY-Net 经 `paper-search read arxiv 2203.01248` 提取（`/tmp/papers/waveynet.txt`）。
