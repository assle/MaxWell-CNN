# MaxWell-CNN 代理模型可优化方向调研

## 目的

基于 `docs/reports/2026-07-08-pinn-em-training-methods-survey.md` 与
`docs/reports/2026-07-09-residual-ruler-and-angle-invariance.md` 两份调查报告，
对照**一手来源**（arXiv 论文摘要/正文 + 项目源码）核验报告中的论断，并给出
MaxWell-CNN 下一阶段可优化方向的优先级排序与项目落点。

## 方法

- 一手来源：arXiv API（`https://export.arxiv.org/api/query`，仅取摘要）+
  arXiv HTML 全文（`arxiv.org/html/<id>`）核验关键论断。
- 项目源码：`src/maxwell_train/input_channels.py`、`physics.py`、`models/unet.py`、
  `losses.py`、`metrics.py`、`configs/train_unet_heprior_lphys_0_maskmetrics.yaml`。
- 本环境无 paper-search-mcp、无后台 agent，全部前台核验。

## ⚠️ 关键更正（一手来源证伪报告论断）

**报告原论断**："2411.18733 明确报告 DeepONet 泛化到未见入射角--本项目 ≥60° 外推
的最贴近类比。"

**一手来源核验（正文 HTML）**：2411.18733 的实验设定是**PEC 金属球散射、输入空间为
频率、用主动学习采集频率**，"unseen"指未见**频率**（80 个未见频率样本测试），
全文无 "incident angle / angle of incidence / oblique" 等词。即该论文泛化的是
**频率**，不是入射角；金属球各向同性，入射角对其无意义。

**含义**：项目 ≥60° 入射角外推**在已调研 7 篇论文中无直接先例**。补充 arXiv 关键词
检索（incidence angle + neural operator/surrogate + electromagnetic）也未命中直接
相关文献。因此"换神经算子就能解决角度外推"**缺乏文献支撑**，角度外推仍是欠文档化、
确有难度的方向。本报告据此调整优先级，不再以 2411.18733 作为角度外推的依据。

## 一手来源核验表

| 论断 | 报告来源 | 核验结果 | 核验依据 |
|---|---|---|---|
| 散射场拆分（total=incident+scattered）降低学习难度、缓解谱偏置 | 2404.09794 | ✅ 成立 | 摘要："splitting the total wave into a tapered continuation of the incoming wave and a remaining scattered wave" |
| 复值网络优于 6 实通道处理复值 Maxwell 场 | 2411.18733 | ✅ 成立（架构点） | 正文："real-valued approach to inherently complex-valued data performs poorly in terms of efficient architecture, convergence, and generalization" |
| 复值 DeepONet 泛化到未见入射角 | 2411.18733 | ❌ 证伪 | 正文：泛化对象是未见**频率**（主动学习采集），非入射角 |
| SOTA FDTD 代理用纯数据损失、物理烘焙进架构，弃用 Maxwell 残差损失 | 2406.17810 | ✅ 成立 | 正文：损失=逐帧归一化 L2（N-L2Norm，与本项目 `relative_field_error` 同定义）；明确把"U-Net+Maxwell residual loss（MaxwellNet/WaveYNet）"列为旧路线；物理在"causality-constrained permittivity-aware dynamic convolution" |
| FNO 在 EM 散射上数据效率优于 U-Net | 2302.01934 | 🟡 摘要级支持 | 摘要："modified Fourier neural operator as a surrogate solver for electromagnetic scattering problems and compare its data efficiency to existing methods"（全文 HTML 不可用，未核正文） |
| Fourier-feature 编码治谱偏置/高频 | 2409.03536, 2407.20833 | ✅ 成立（仅对坐标 MLP/PINN） | 摘要：FF-PINN 缓解 spectral bias，建模高频波传播；主要针对坐标->场的 PINN，非卷积 U-Net |
| 真值场在 clean interior 满足 Maxwell（标尺没坏，1.64 是旧值） | 本项目诊断 | ✅ 成立 | `physics.py` `masked_maxwell_curl_residual` 复现 test 均值 0.079（λ=1.55 时 0.022）；1.64 来自重构前旧代码 |
| 数据对入射角不变（bug） | 本项目诊断 | ✅ 成立 | 0°->70° 场 rel_L2 仅 0.37%；根因 `meep_backend.py` 源无 `amp_func` 相位坡度 |

## P0 前置条件（阻塞，非可选）

**必须先修数据生成再谈任何模型侧优化。** `2026-07-09-residual-ruler-and-angle-invariance.md`
已证：当前数据对入射角不变（0°->70° 仅差 0.37%），"≥60° 外推"是假外推--目标场近似不变，
只有输入的 `incident_*` 先验随角度变（OOD），模型被 OOD 输入误导。**物理损失/换架构/
散射场表述都无法解决"场不随角度变"**，因为没有角度物理可学。

- 落点：`src/maxwell_fdtd/meep_backend.py` 源加 `amp_func` 相位坡度（上 session 已实现高斯
  版，工作树已回退）；用户已选定 **平行光 + 相位坡度**（option B），保留 0–70° 与 ≥60° test。
- 配套：稳态收敛检查（单 case 200 vs 400，`simulation_time` 无衰减停机判据）。
- 注意：`input_channels.py:incident_field_prior` 用解析平面波 `exp(i k0(cosθ(x−x_src)+sinθ y))`
  作为先验；**数据修复后该先验才与 FDTD 实际入射场一致**（修复前源恒正入射，先验却随角度变，
  正是 OOD 错配的根因）。故 P0 也是 P1（散射场拆分）正确性的前提。

## 优化方向（按优先级）

### P1｜散射场目标重构（低成本，强支撑）

- **依据**：2404.09794（摘要核验）将 total 拆为 incident continuation + scattered，
  缓解谱偏置、加速训练；2411.18733 也用 incident->scattered 映射。
- **项目落点**：当前 `models/unet.py` 预测总场 6 通道；`input_channels.py` 已有角度正确的
  解析入射场先验（`incident_field_prior`，返回 Ez/Hx/Hy 实虚）。改动 = 训练目标改为
  `target_sct = target_total − incident_prior`（复数逐通道），评估时 `pred_total = pred_sct + incident_prior`。
- **预期收益**：入射场平滑已知、模型只学散射扰动，降低学习难度；对 ≥60° 外推尤其有利
  （外推区入射场仍由解析先验精确给出，模型只需外推"扰动"）。
- **注意**：与 `CONTEXT.md:Steady-state complex field`（明确 _Avoid_: scattered field）冲突，
  属刻意改契约，需新增词条并记录 ADR。
- **工作量**：小（损失/评估加减一层 incident 即可，数据契约不变）。

### P2｜复值 U-Net（中成本，强支撑）

- **依据**：2411.18733（正文核验）复值 DeepONet 在架构效率、收敛、泛化上优于实值拆通道。
- **项目落点**：当前 `models/unet.py` 是实值 Conv-BN-ReLU，6 实通道（hx/hy/ez 各实虚）。
  改为复值卷积（复权重）+ modReLU/CReLU，3 复通道；BN 用复数版或拆实虚。
- **预期收益**：尊重复数代数（场本征复值），等效参数减半，收敛/泛化更好；与 P1 天然耦合
  （散射场是复值）。
- **工作量**：中（需复值卷积实现 + 复值 BN；PyTorch 无原生复 Conv2d 权重，需自写或用
  `torch.cfloat` 手动实现）。
- **风险**：复值 BN / 初始化需调；与现有 `FieldChannelStandardizer`（按实通道标准化）需对齐。

### P3｜物理烘焙进架构：permittivity-aware 卷积（中高成本，强信号）

- **依据**：2406.17810（正文核验）SOTA 路线是"causality-constrained permittivity-aware
  dynamic convolution"，把 ε 依赖的传播行为显式编码进卷积，而非用残差损失。
- **项目落点**：当前 ε 仅作输入通道喂入实值 U-Net。改为 ε 条件化卷积（dynamic conv，
  权重由 ε 图生成），让网络在透镜界面（ε 间断）处自适应。
- **预期收益**：界面间断是本项目高频/难点之一（λ=0.95 + 透镜边界）；ε-aware 卷积直接编码
  介质跳变，比残差损失更直接。这是文献最支持的"物理融入"方式。
- **注意**：PIC2O-Sim 是时域自回归，"causality-aware 感受野"不直接迁移到稳态频域；
  但 permittivity-aware dynamic conv 的思想可迁移。
- **工作量**：中高（dynamic conv + 调参）。

### P4｜神经算子骨干（FNO）替代 U-Net（中成本，摘要级支撑）

- **依据**：2302.01934（摘要）FNO 作 EM 散射代理并对比数据效率；2406.17810 用神经算子骨干。
- **项目落点**：`models/unet.py` 换为 FNO（全局谱卷积，天然适配波动场与复值）。
- **预期收益**：波动场的归纳偏置更好；FNO 在频域全局耦合，对稳态场天然合适。
- **⚠️ 诚实限定**：**无文献证据 FNO 能解决入射角外推**（最接近的 2411.18733 泛化的是频率）。
  应定位为"更好的波动归纳偏置 + 数据效率"，而非"解决 ≥60° 外推"。
- **工作量**：中（FNO 实现成熟，但需适配本项目 [122,202] 非方网格 + 复值）。

### P5｜角度主动采样/课程（低成本，可迁移的文献思路）

- **依据**：2411.18733（正文）用主动学习采集**频率**以最大化信息增益，少量样本泛化到未见频率。
  思路可迁移到**入射角**。
- **项目落点**：当前 `configs/lens_sweep_v1.yaml` 角度等距 0–70° 步长 5。可在 train/val 角度上
  做非均匀采样（外推边界 55° 附近加密，或用 acquisition function 选角），提升 ≥60° 外推。
- **预期收益**：这是对"角度外推"最直接、文献思路最可迁移的杠杆（虽原论文是频率）。
- **工作量**：小到中（改采样策略 + 重生成部分数据）。

### P6｜若保留物理残差损失：自适应加权替代手扫 lambda（低成本，弱优先）

- **依据**：PINN 文献（2404.09794 / 2409.03536 讨论 NTK 加权、SA-PINN）。
- **项目落点**：当前 `configs/train_unet_heprior_l*.yaml` 是手扫 lambda（0/1e-5/1e-4/3e-4/1e-3）。
  改为 NTK/SA-PINN 式自适应加权。标尺已修好（~0.08，非 1.64），残差项可用。
- **预期收益**：有限。PIC2O-Sim 信号是数据丰富代理应**弃用**残差损失转架构内嵌（P3），
  故此方向优先级最低。
- **工作量**：小。

### P7｜指标与切分细化（项目内，低成本，必要）

- **依据**：本项目交接待办（非文献）。
- **项目落点**：`metrics.py` 已有 per-channel `relative_field_error`；补**内插 vs 外推 test 子集**
  分别汇总（当前 test 全是 ≥60° 外推，无内插 test 对照），并盯 **Hx 通道 p90 尾部**。
- **预期收益**：P1–P5 是否真改善"角度外推尾部"必须有可分辨的度量，否则无法判优劣。
- **工作量**：小。

## 优先级总览

| 优先级 | 方向 | 文献支撑 | 工作量 | 对 ≥60° 外推 |
|---|---|---|---|---|
| P0 | 修数据生成（amp_func 相位坡度）+ 重生成 + 稳态检查 | 项目诊断 | 中 | 阻塞前提 |
| P1 | 散射场目标重构 | 强（2404.09794） | 小 | 直接有利 |
| P2 | 复值 U-Net | 强（2411.18733） | 中 | 间接（收敛/泛化） |
| P3 | ε-aware 架构内嵌物理 | 强信号（2406.17810） | 中高 | 间接（界面/高频） |
| P4 | FNO 骨干 | 摘要级（2302.01934） | 中 | 无直接证据 |
| P5 | 角度主动采样/课程 | 可迁移（2411.18733） | 小中 | 最直接杠杆 |
| P6 | 自适应物理损失加权 | 弱（PINN 文献） | 小 | 有限 |
| P7 | 指标/切分细化 | 项目内 | 小 | 度量前提 |

**建议路径**：P0（阻塞）→ P7（度量前提）→ P1（低成本强支撑）→ P5（对外推最直接）→
P2/P3（架构升级）。P4/P6 视 P1–P3 结果再议。**不要在角度未生效的数据上跑 P1–P6**
（被混淆变量污染）。

## 参考（一手来源）

- arXiv:2406.17810 PIC2O-Sim（Ma et al., 2024）— 正文核验：纯数据 L2 损失、permittivity-aware
  dynamic conv、把 U-Net+Maxwell 残差列为旧路线。
- arXiv:2404.09794 散射场 PINN（Dörfler et al., 2024）— 摘要核验：total=incident+scattered 拆分。
- arXiv:2411.18733 复值 DeepONet（Jiang et al., 2024）— 正文核验：复值架构优于实值拆通道；
  **泛化对象为未见频率（主动学习），非入射角**（更正报告论断）。
- arXiv:2302.01934 FNO EM 散射（Augenstein et al., 2023）— 摘要级：FNO 数据效率对比。
- arXiv:2407.20833 间断介质 PINN（Nohra & Dufour, 2024）— 摘要：level-set 界面 + 高频输入富化。
- arXiv:2409.03536 FF-PINN 非光滑（Ding et al., 2024）— 摘要：Fourier feature 治谱偏置（坐标 MLP）。
- arXiv:2504.12144 Maxwell PINN 收敛（Shaviner et al., 2025）— 摘要：PINN 在 Maxwell 收敛困难。

核验方式：arXiv API（摘要）+ `arxiv.org/html/<id>`（正文关键词检索）。复现：见本报告各条核验依据。
