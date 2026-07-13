# MaxWell-CNN

MaxWell-CNN 为透镜场替代建模生成电磁仿真数据集。本 context 定义讨论仿真样本、透镜几何、场导出与下游模型训练时使用的项目通用语言。

## Language

**FDTD dataset**:
用于训练替代模型的一组 FDTD 电磁仿真数据。
_Avoid_: Raw data, examples

**Simulation case**:
一个完整定义的单次仿真样本，包含几何、材料、光源、监视区域和导出场。
_Avoid_: Sample, scene, run

**Parameter sweep**:
为生成一个 FDTD dataset 而将逐样本参数取值展开成多个仿真样本的受控参数扫描。
_Avoid_: Manual case list, ad hoc batch

**Symmetric biconvex lens**:
左右两个曲面关于透镜中心对称的介质双凸透镜，口径定义可用的横向范围。
_Avoid_: Lens block, circle lens, generic lens

**Thirteen-pillar lens**:
由 13 根并排的小柱组成的紧凑透镜形状；中间小柱最窄，向两侧对称地逐步变宽。不同仿真样本可改变最小宽度、最大宽度、小柱长度和小柱间距，但所有小柱仍使用项目既有的透镜材料，周围仍是空气。
_Avoid_: Metal-substrate metalens, material-modified lens, symmetric biconvex lens

**Pillar-width profile**:
十三柱透镜中由最小宽度和最大宽度共同确定的左右对称宽度规则：中央小柱取最小宽度，越靠外越宽，最外侧两根取最大宽度，中央至外侧的每一步宽度增量相同；每根小柱的宽度不是随机抽取。
_Avoid_: Random pillar widths, independent pillar sizing

**Pillar length**:
每根小柱沿光主要传播方向的相同长度。
_Avoid_: Pillar width, array span

**Fiber-end anchor**:
十三根小柱共同的左侧起点，即光纤平整出光口所在的固定位置；小柱长度变化只向右侧延伸，固定高斯光源位于其左侧 0.2 微米。
_Avoid_: Center-anchored pillars, variable source-to-pillar distance

**Pillar pitch**:
相邻两根小柱中心之间的相同距离，沿小柱排列方向测量。
_Avoid_: Pillar width, random gap

**Pillar gap**:
相邻两根小柱的边缘之间保留的空气距离；它必须为正，避免两根小柱连接成一整块材料。
_Avoid_: Pillar pitch, overlapping pillars

**Pillar-array span**:
从一侧最外小柱的外边缘到另一侧最外小柱的外边缘的完整排列宽度；它必须完整放在不含吸收边缘带的物理仿真区域内。
_Avoid_: Pillar pitch, computational-cell height

**Pillar geometry variant**:
一套完整确定十三柱透镜形状的尺寸组合；同一变体在所有入射角下保持完全相同，只有光照条件改变。
_Avoid_: Single pillar parameter, incident-angle case

**Geometry-held-out split**:
按完整小柱几何变体而非按单个仿真样本划分训练、验证和测试；三个组不共享任何几何变体。
_Avoid_: Random case split, incident-angle-only split

**Reproducible coverage sampling**:
用固定随机种子在每个可变尺寸的允许范围内尽量均匀选取几何变体的方式；它同时保证相同配置可再次生成同一组有效光栅。
_Avoid_: Unseeded random sampling, Cartesian sweep of every dimension

**Aperture**:
透镜沿 `y` 方向的完整通光口径，不是半口径，也不是沿 `x` 方向的厚度。
_Avoid_: Radius, half aperture, lens thickness

**Center thickness**:
透镜在中心线处沿主传播方向 `x` 测得的最大总厚度。
_Avoid_: Aperture, sag, radius

**Radius of curvature**:
第一版左右两个曲面共同使用的圆弧曲率半径，不表示左右表面不同半径。
_Avoid_: Lens radius, aperture radius, separate surface radii

**Sag**:
单侧曲面从口径边缘到中心线的 `x` 方向弓高，用于判断中心厚度是否足以容纳左右两个凸面。
_Avoid_: Thickness, aperture, radius

**Lens center**:
对称双凸透镜的几何中心和对称中心，用 `lens_center_x_um` 与 `lens_center_y_um` 在域中心坐标系中表示。
_Avoid_: Source center, domain center, focal point

**Lens placement**:
透镜放置约束要求整片透镜外接范围都位于非 PML 物理区域内，而不只是 `lens_center_x_um` 和 `lens_center_y_um` 位于其中。
_Avoid_: Center-only placement, PML-overlapping lens

**Domain-centered coordinate system**:
以仿真区域中心为原点的坐标约定，几何和光源位置都相对该原点描述。
_Avoid_: Image coordinates, corner-origin coordinates

**Computational cell**:
由 `domain_size_x_um` 和 `domain_size_y_um` 定义的完整 Meep 仿真区域总尺寸，包含四周 PML 吸收层。
_Avoid_: Non-PML physical domain, exported domain

**Non-PML physical domain**:
从完整 computational cell 四周扣除 PML 吸收层后剩下的物理仿真区域，不包含 PML。
_Avoid_: Whole computational cell, PML region

**PML thickness**:
完整 computational cell 每一侧 PML 吸收边界层的厚度，不是四周合计厚度。
_Avoid_: Total PML width, non-PML margin

**Incident angle**:
入射光相对主传播方向 `+x` 的偏转角，单位为度；正角度表示从 `+x` 朝 `+y` 方向逆时针偏转，不是相对 y 轴的夹角。
_Avoid_: Rotation, source tilt, y-axis angle

**Incident-angle input encoding**:
训练侧从 HDF5 中保存的 `incident_angle_deg` 派生出的入射角输入编码，推荐使用 `sin(angle)` 和 `cos(angle)` 两张 map，而不是直接使用角度值 map。
_Avoid_: Raw angle map, rotation feature

**Fixed fiber-exit illumination**:
十三柱透镜数据集使用的单一光纤出射光照条件；它以中心最亮、向两侧平滑变暗的固定高斯光斑表示，不把入射角作为变化参数或模型输入。
_Avoid_: Incident-angle sweep, plane-wave angle input

**Mode-field diameter**:
光纤出口处主要光斑的有效直径，不等同于光纤玻璃芯的物理直径；本项目在 1.55 微米波长下固定为 10.4 微米。
_Avoid_: Fiber-core diameter, variable beam width

**Incident field prior**:
训练侧输入中表示背景入射平面波已知场分量的先验通道，与介电常数图和场数据使用同一个监视区域。
_Avoid_: Incident label, scattered-field target, learned field correction

**Source plane**:
单个仿真样本中的连续波平面源位置；在第一版 `+x` 主传播方向下，它必须位于非 PML 物理区域内并位于透镜左侧。
_Avoid_: Point source, PML source, right-side source

**Normalized source amplitude**:
第一版固定为 `1.0` 的归一化光源振幅，用于保持不同仿真样本的场尺度一致，不作为可变训练参数。
_Avoid_: Variable power, intensity label

**Resolution**:
`x` 和 `y` 两个方向上每微米的网格像素数；网格间距为 `dx = dy = 1 / resolution` 微米。
_Avoid_: Grid spacing, pixel size

**Resolution-convergence check**:
把同一仿真分别用较粗和较细网格计算，再比较得到的场；若差异足够小，较粗网格可用于批量数据生成以减少时间。
_Avoid_: Unchecked low-resolution simulation, visual-only comparison

**Simulation time**:
单个仿真样本在 Meep 中运行的时长，使用 Meep 归一化时间单位，不是物理秒。
_Avoid_: Seconds, physical duration

**Wavelength**:
按背景介质约定给定的光源波长，单位为微米；透镜材料内部的有效波长由介电常数隐含决定，不作为单独输入。
_Avoid_: In-lens wavelength, effective material wavelength

**Relative permittivity**:
仿真中使用的无量纲相对介电常数，对应 `epsilon_air`、`epsilon_lens` 和导出的介电常数图，不是 SI 绝对介电常数。
_Avoid_: Absolute permittivity, refractive index

**Epsilon map**:
在与场数据相同监视区域上采样得到的相对介电常数网格图，可直接作为模型输入通道。
_Avoid_: Whole-cell material function, refractive-index map

**TMz polarization**:
二维横磁极化约定，关注的场分量为 `Ez`、`Hx` 和 `Hy`。
_Avoid_: TM, transverse magnetic mode

**Steady-state complex field**:
连续波仿真达到设定提取时间后采样得到的总复数稳态场响应，不减去入射场参考。
_Avoid_: Scattered field, incident-subtracted field, snapshot, raw time series

**Direct total-field target**:
十三柱透镜模型直接预测包含固定光纤出射响应在内的完整 Hx、Hy、Ez 复场；不使用无小柱参考场，也不做入射场相减。
_Avoid_: Scattered-field target, incident-reference subtraction

**Scattered-field prediction target**:
训练侧把替代模型预测目标从总场改为散射场（导出总场减去按 incident field calibration 标定的入射场先验）；监督损失与通道标准化在散射场上计算，评估指标与物理残差在重构总场（散射 + 标定入射）上计算。HDF5 导出仍是总场（见 Steady-state complex field），此为训练侧决策，不与导出契约冲突（ADR-0015）。
_Avoid_: Total-field prediction target, learned incident wave, raw prior subtraction (beta=1)

**Faraday-derived field prediction**:
训练侧结构改造（issue #31）：网络只预测散射场 Ez（2 实通道），由离散 Faraday 定律推导散射场 Hx/Hy（Hx=(1/iω)∂Ez/∂y、Hy=-(1/iω)∂Ez/∂x），使 Faraday 耦合由构造恒等满足而非靠损失惩罚（WaveY-Net arXiv:2203.01248 的对偶）。总场按 total_Ez = scattered_Ez + β·incident_Ez、total_H = Faraday(total_Ez) 重构，评估仍在总场上算。是 Scattered-field prediction target 的结构变体（2 通道 Ez + 推导 H，而非 6 通道全预测）。HDF5 导出仍是总场；不 import Meep（ADR-0005、ADR-0018）。
_Avoid_: Six-channel full-field prediction, learned H field, curl-residual-penalized coupling

**Incident field calibration (β)**:
把解析入射场先验按复标量 β 标定到该 case FDTD 实际尺度的操作，使 scattered = total − β·prior；β 由该 case 全场三分量最小二乘 total ≈ β·prior 拟合，因 FDTD 线源驱动入射波的幅度/相位与解析单位先验不一致（故 β=1 的原始相减有害）。
_Avoid_: Unit-amplitude prior subtraction, raw prior subtraction (beta=1)

**Field channel**:
由物理场分量拆出的一个实值导出通道，例如 `Hx`、`Hy` 或 `Ez` 的实部或虚部。
_Avoid_: Feature map, tensor channel

**Field channel order**:
导出稳态复场在 HDF5 中固定使用的通道顺序（`hx_real`、`hx_imag`、`hy_real`、`hy_imag`、`ez_real`、`ez_imag`），是训练和可视化代码共同依赖的数据契约。
_Avoid_: Arbitrary channel order, component list

**Columnar HDF5 parameter group**:
按列存储仿真样本标量参数的 HDF5 group，每个参数对应一个 `[N]` dataset，例如 `/lens_params/aperture_um`。
_Avoid_: JSON metadata blob, mixed attribute group

**Case ID**:
HDF5 dataset 中单个仿真样本的稳定行标识，与 `epsilon`、`fields` 和各个参数列的同一行对应。
_Avoid_: Progress counter, temporary loop index

**HDF5 schema attribute**:
用于记录整份文件都相同的数据契约常量的 HDF5 文件级 attribute，例如 `coordinate_unit`、`backend`、`simulation_dim`、`polarization`、`field_component_order`，不用于存储逐样本变化的参数。
_Avoid_: Per-case parameter, JSON parameter blob

**Fixed-shape training dataset**:
所有仿真样本共享同一个导出 `Ny x Nx` 介电常数和场网格的 FDTD dataset，使一次训练只需要一种输入输出张量形状。
_Avoid_: Variable-size dataset, mixed-resolution batch

**Monitor region**:
为导出仿真样本而提取介电常数和场值的空间区域。
_Avoid_: Crop, observation window

**Full-domain monitor**:
排除 PML 吸收层后的完整物理仿真区域，不包含用于边界吸收的 PML 区域。
_Avoid_: Whole computational cell, PML-inclusive domain

**After-lens monitor**:
从透镜最大 `x` 位置右侧再偏移可选 `margin_um` 后开始，到非 PML 右边界结束的矩形监视区域。
_Avoid_: Right half of lens, lens-center-right region

**Focal-region monitor**:
用户显式指定中心点和尺寸的焦点附近矩形监视区域；第一版不表示程序会自动估算焦点。
_Avoid_: Automatic focus finder, full after-lens field

**Custom-box monitor**:
由用户直接指定四个边界（`x_min_um`、`x_max_um`、`y_min_um`、`y_max_um`）的自定义矩形监视区域；它可以表示任意感兴趣区域，但仍必须位于非 PML 物理区域内。
_Avoid_: Focal preset, unconstrained box, PML region

**Surrogate model**:
用于近似 FDTD 场响应的学习模型，目标是替代昂贵的仿真计算。
_Avoid_: CNN, predictor

**Supervised baseline**:
只用场标签误差训练得到的替代模型，用来作为判断物理残差是否带来改进的基准；即使场误差最低，也不能作为本项目最终模型。
_Avoid_: Final model, physics-informed model, untrained comparison

**Physics-informed surrogate model**:
同时使用场标签监督和非零物理残差项训练的替代模型，是本项目最终模型选择的必要条件。
_Avoid_: Supervised baseline, data-only model, residual-only model

**Final model candidate**:
满足物理信息训练条件的最终候选替代模型；它的相对场误差应有竞争力，物理残差不能明显差于监督基线。
_Avoid_: Supervised baseline winner, lowest-median-only model, data-only final model

**Primary baseline**:
被指定为后续替代模型改进对比基准的参考 physics-informed surrogate 实例（具体实例见 ADR-0016）；区别于 supervised baseline（纯监督对照模型类型），它是被选定的参照点，会随阶段推进重新指定。
_Avoid_: Supervised baseline, baseline model, best run

**Training-side channel standardization**:
训练侧按整份数据集的统计量对每个导出场通道做可逆标准化，HDF5 中的场值仍保持原始 FDTD 尺度。
_Avoid_: Source amplitude normalization, per-sample normalization, HDF5 rescaling

**Training run**:
一次训练命令执行及其配置解析后的完整结果记录；每次 training run 都必须唯一保存，不能覆盖旧结果。
_Avoid_: Experiment, training session, reusable output slot

**Parameter-held-out split**:
按光源或透镜参数范围留出训练、验证和测试集合，用来评估替代模型在随机逐行切分之外的泛化能力。
_Avoid_: Pure random split, row-only split

**Random held-out split**:
按 incident angle 分层随机留出训练、验证和测试集合的切分策略（issue #31）：每个角度值（含 ≥60°）按比例随机留出一部分进入 test，使 test 跨全角度范围、是内插而非外推留出；全部角度纳入训练。固定 seed 下确定可复现。主指标从外推 test 重定位为内插 test，与文献对齐；Parameter-held-out split 保留为次要 stress-test（ADR-0018）。
_Avoid_: Extrapolation-only test, angle-range-exclusive split

**Physics residual**:
把模型预测的复数稳态场代回 Maxwell 方程后得到的方程不满足程度。
_Avoid_: Data loss, label error, visual error

**Relative field error**:
在所有导出场通道上计算全场 L2 误差，并除以目标场全场 L2 范数得到的归一化场预测误差，用作论文和汇报中的主比较指标。
_Avoid_: Accuracy, classification score, raw RMSE

**Full-domain physics residual**:
在导出的整个监视区域上计算的物理残差，暂不排除光源附近、材料边界或区域边缘。
_Avoid_: Masked residual, clean-interior residual

**Masked physics residual**:
只在经过掩膜筛选后的网格点上计算的物理残差，用于避免把源平面、监视区域边缘或材料界面附近的离散误差混入同一个平均值。
_Avoid_: Full-domain residual, unmasked residual

**Clean-interior region**:
用于 masked physics residual 的干净内部区域；它保留 full-domain 的整体范围，但排除光源平面附近、监视区域边缘以及材料界面带。
_Avoid_: Whole monitor region, after-lens monitor, focal-region monitor

**Maxwell curl residual**:
一种一阶物理残差，用来检查预测的 `Hx`、`Hy` 与 `Ez` 复数稳态场之间的旋度耦合关系。
_Avoid_: Ez-only residual, Helmholtz-only residual

**Ez wave-equation residual**:
预测 Ez 上的二阶物理残差 ∇²Ez + ω²ε Ez（issue #31）：ε-aware（逐格点相对介电常数），对应 Ampere 一致性；Faraday 耦合已由 Faraday-derived field prediction 的构造恒等满足，故物理约束聚焦在唯一被预测的 Ez 上。在重构总场上算（ADR-0015）；真值 Ez 上近零（有效标尺），对应既有 Maxwell curl residual ~0.08 的标尺语义。与 Maxwell curl residual（三分量一阶 curl）并列。
_Avoid_: Three-component curl residual, Faraday-penalized residual

**Normalized training units**:
训练侧计算物理残差时沿用 FDTD dataset 的微米坐标尺度以及 Meep 风格的归一化频率和介电常数，不切换到 SI 单位。
_Avoid_: SI residual units, absolute permittivity constants
