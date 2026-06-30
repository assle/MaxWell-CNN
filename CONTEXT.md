# MaxWell-CNN

MaxWell-CNN generates electromagnetic simulation datasets for lens-field surrogate modeling. This context defines the project language used when discussing simulation cases, lens geometry, field exports, and downstream model training.

## Language

**FDTD dataset**:
A collection of electromagnetic field simulations generated with finite-difference time-domain methods for downstream surrogate-model training. 中文：用于训练替代模型的一组 FDTD 电磁仿真数据。
_Avoid_: Raw data, examples

**Simulation case**:
One fully specified FDTD run, including geometry, materials, source condition, monitor region, and exported fields. 中文：一个完整定义的单次仿真样本，包含几何、材料、光源、监视区域和导出场。
_Avoid_: Sample, scene, run

**Parameter sweep**:
A controlled set of per-case parameter values expanded into multiple simulation cases for one FDTD dataset. 中文：为生成一个 FDTD dataset 而将逐样本参数取值展开成多个仿真样本的受控参数扫描。
_Avoid_: Manual case list, ad hoc batch

**Symmetric biconvex lens**:
A dielectric lens whose two curved surfaces are symmetric around the lens center and whose aperture defines the usable transverse extent. 中文：左右两个曲面关于透镜中心对称的介质双凸透镜，口径定义可用的横向范围。
_Avoid_: Lens block, circle lens, generic lens

**Aperture**:
The full usable transverse extent of the lens along the `y` direction, spanning from `-aperture_um / 2` to `+aperture_um / 2` around the lens center. 中文：透镜沿 `y` 方向的完整通光口径，不是半口径，也不是沿 `x` 方向的厚度。
_Avoid_: Radius, half aperture, lens thickness

**Center thickness**:
The maximum lens thickness measured along the `x` direction on the centerline `y = lens_center_y_um`. 中文：透镜在中心线处沿主传播方向 `x` 测得的最大总厚度。
_Avoid_: Aperture, sag, radius

**Radius of curvature**:
The shared circle radius used by both curved surfaces of the first-version symmetric biconvex lens. 中文：第一版左右两个曲面共同使用的圆弧曲率半径，不表示左右表面不同半径。
_Avoid_: Lens radius, aperture radius, separate surface radii

**Sag**:
The `x`-direction depth of one curved surface from the aperture edge to the lens centerline for a symmetric biconvex lens. 中文：单侧曲面从口径边缘到中心线的 `x` 方向弓高，用于判断中心厚度是否足以容纳左右两个凸面。
_Avoid_: Thickness, aperture, radius

**Lens center**:
The geometric center and symmetry point of a symmetric biconvex lens, expressed in the domain-centered coordinate system. 中文：对称双凸透镜的几何中心和对称中心，用 `lens_center_x_um` 与 `lens_center_y_um` 在域中心坐标系中表示。
_Avoid_: Source center, domain center, focal point

**Lens placement**:
The requirement that the full lens extent, not just the lens center, stays inside the non-PML physical domain. 中文：透镜放置约束要求整片透镜外接范围都位于非 PML 物理区域内，而不只是 `lens_center_x_um` 和 `lens_center_y_um` 位于其中。
_Avoid_: Center-only placement, PML-overlapping lens

**Domain-centered coordinate system**:
The coordinate convention where the simulation domain center is the origin and geometry/source locations are described relative to that origin. 中文：以仿真区域中心为原点的坐标约定，几何和光源位置都相对该原点描述。
_Avoid_: Image coordinates, corner-origin coordinates

**Computational cell**:
The full Meep simulation cell defined by `domain_size_x_um` and `domain_size_y_um`, including PML layers. 中文：由 `domain_size_x_um` 和 `domain_size_y_um` 定义的完整 Meep 仿真区域总尺寸，包含四周 PML 吸收层。
_Avoid_: Non-PML physical domain, exported domain

**Non-PML physical domain**:
The physical simulation region that remains after subtracting `pml_thickness_um` from each side of the computational cell. 中文：从完整 computational cell 四周扣除 PML 吸收层后剩下的物理仿真区域，不包含 PML。
_Avoid_: Whole computational cell, PML region

**PML thickness**:
The thickness of the absorbing boundary layer on each side of the computational cell. 中文：完整 computational cell 每一侧 PML 吸收边界层的厚度，不是四周合计厚度。
_Avoid_: Total PML width, non-PML margin

**Incident angle**:
The source propagation angle in degrees, measured relative to the main `+x` propagation direction, with positive angles rotating from `+x` toward `+y`; it is not measured relative to the y-axis. 中文：入射光相对主传播方向 `+x` 的偏转角，单位为度；正角度表示从 `+x` 朝 `+y` 方向逆时针偏转，不是相对 y 轴的夹角。
_Avoid_: Rotation, source tilt, y-axis angle

**Incident-angle input encoding**:
The training-side representation that derives `sin(angle)` and `cos(angle)` maps from the stored `incident_angle_deg` value for each simulation case. 中文：训练侧从 HDF5 中保存的 `incident_angle_deg` 派生出的入射角输入编码，推荐使用 `sin(angle)` 和 `cos(angle)` 两张 map，而不是直接使用角度值 map。
_Avoid_: Raw angle map, rotation feature

**Incident field prior**:
The training-side input representation of the background incident plane wave's known field components, aligned to the same monitor region as the epsilon map and field data. 中文：训练侧输入中表示背景入射平面波已知场分量的先验通道，与介电常数图和场数据使用同一个监视区域。
_Avoid_: Incident label, scattered-field target, learned field correction

**Source plane**:
The planar continuous-wave source location for a simulation case, positioned inside the non-PML physical domain and to the left of the lens for the fixed `+x` main propagation direction. 中文：单个仿真样本中的连续波平面源位置；在第一版 `+x` 主传播方向下，它必须位于非 PML 物理区域内并位于透镜左侧。
_Avoid_: Point source, PML source, right-side source

**Normalized source amplitude**:
The fixed first-version source amplitude value `1.0`, used to keep field scales consistent across simulation cases. 中文：第一版固定为 `1.0` 的归一化光源振幅，用于保持不同仿真样本的场尺度一致，不作为可变训练参数。
_Avoid_: Variable power, intensity label

**Resolution**:
The number of grid pixels per micrometer in both `x` and `y`, matching Meep's resolution convention. 中文：`x` 和 `y` 两个方向上每微米的网格像素数；网格间距为 `dx = dy = 1 / resolution` 微米。
_Avoid_: Grid spacing, pixel size

**Simulation time**:
The Meep runtime duration for a simulation case, expressed in Meep time units. 中文：单个仿真样本在 Meep 中运行的时长，使用 Meep 归一化时间单位，不是物理秒。
_Avoid_: Seconds, physical duration

**Wavelength**:
The source wavelength specified in micrometers using the background-medium convention. 中文：按背景介质约定给定的光源波长，单位为微米；透镜材料内部的有效波长由介电常数隐含决定，不作为单独输入。
_Avoid_: In-lens wavelength, effective material wavelength

**Relative permittivity**:
The dimensionless material permittivity used by the simulation, represented by `epsilon_air`, `epsilon_lens`, and the exported epsilon map. 中文：仿真中使用的无量纲相对介电常数，对应 `epsilon_air`、`epsilon_lens` 和导出的介电常数图，不是 SI 绝对介电常数。
_Avoid_: Absolute permittivity, refractive index

**Epsilon map**:
The exported relative-permittivity grid sampled over the same monitor region as the field data. 中文：在与场数据相同监视区域上采样得到的相对介电常数网格图，可直接作为模型输入通道。
_Avoid_: Whole-cell material function, refractive-index map

**TMz polarization**:
The 2D transverse-magnetic polarization convention where `Ez`, `Hx`, and `Hy` are the field components of interest. 中文：二维横磁极化约定，关注的场分量为 `Ez`、`Hx` 和 `Hy`。
_Avoid_: TM, transverse magnetic mode

**Steady-state complex field**:
The total complex-valued field response sampled after the continuous-wave simulation has reached its configured extraction time, without subtracting an incident-field reference. 中文：连续波仿真达到设定提取时间后采样得到的总复数稳态场响应，不减去入射场参考。
_Avoid_: Scattered field, incident-subtracted field, snapshot, raw time series

**Field channel**:
One exported real-valued slice derived from a physical field component, such as the real or imaginary part of `Hx`, `Hy`, or `Ez`. 中文：由物理场分量拆出的一个实值导出通道，例如 `Hx`、`Hy` 或 `Ez` 的实部或虚部。
_Avoid_: Feature map, tensor channel

**Field channel order**:
The stable HDF5 channel contract for exported steady-state complex fields: `hx_real`, `hx_imag`, `hy_real`, `hy_imag`, `ez_real`, `ez_imag`. 中文：导出稳态复场在 HDF5 中固定使用的通道顺序，是训练和可视化代码共同依赖的数据契约。
_Avoid_: Arbitrary channel order, component list

**Columnar HDF5 parameter group**:
An HDF5 group that stores per-case scalar parameters as one dataset per parameter, each shaped `[N]`. 中文：按列存储仿真样本标量参数的 HDF5 group，每个参数对应一个 `[N]` dataset，例如 `/lens_params/aperture_um`。
_Avoid_: JSON metadata blob, mixed attribute group

**Case ID**:
A stable row identifier for a simulation case inside an HDF5 dataset, aligned with the same row index in `epsilon`, `fields`, and columnar parameter groups. 中文：HDF5 dataset 中单个仿真样本的稳定行标识，与 `epsilon`、`fields` 和各个参数列的同一行对应。
_Avoid_: Progress counter, temporary loop index

**HDF5 schema attribute**:
A file-level HDF5 attribute used for schema-wide constants that apply to every simulation case in the file, such as `coordinate_unit`, `backend`, `simulation_dim`, `polarization`, and `field_component_order`. 中文：用于记录整份文件都相同的数据契约常量的 HDF5 文件级 attribute，不用于存储逐样本变化的参数。
_Avoid_: Per-case parameter, JSON parameter blob

**Fixed-shape training dataset**:
An FDTD dataset whose simulation cases share the same exported `Ny x Nx` epsilon and field grid, allowing one training run to use a single input/output tensor shape. 中文：所有仿真样本共享同一个导出 `Ny x Nx` 介电常数和场网格的 FDTD dataset，使一次训练只需要一种输入输出张量形状。
_Avoid_: Variable-size dataset, mixed-resolution batch

**Monitor region**:
The spatial region from which epsilon and field values are extracted for an exported simulation case. 中文：为导出仿真样本而提取介电常数和场值的空间区域。
_Avoid_: Crop, observation window

**Full-domain monitor**:
A monitor region covering the physical simulation domain after excluding PML layers. 中文：排除 PML 吸收层后的完整物理仿真区域，不包含用于边界吸收的 PML 区域。
_Avoid_: Whole computational cell, PML-inclusive domain

**After-lens monitor**:
A rectangular monitor region that starts to the right of the lens maximum `x` extent, after an optional margin, and extends to the non-PML right boundary. 中文：从透镜最大 `x` 位置右侧再偏移可选 `margin_um` 后开始，到非 PML 右边界结束的矩形监视区域。
_Avoid_: Right half of lens, lens-center-right region

**Focal-region monitor**:
A rectangular monitor region explicitly centered on a user-provided point near the expected focus, with user-provided `x` and `y` sizes. 中文：用户显式指定中心点和尺寸的焦点附近矩形监视区域；第一版不表示程序会自动估算焦点。
_Avoid_: Automatic focus finder, full after-lens field

**Custom-box monitor**:
A user-defined rectangular monitor region specified directly by `x_min_um`, `x_max_um`, `y_min_um`, and `y_max_um`, and still constrained to the non-PML physical domain. 中文：由用户直接指定四个边界的自定义矩形监视区域；它可以表示任意感兴趣区域，但仍必须位于非 PML 物理区域内。
_Avoid_: Focal preset, unconstrained box, PML region

**Surrogate model**:
A learned model trained to approximate the field response that would otherwise require running the FDTD simulation. 中文：用于近似 FDTD 场响应的学习模型，目标是替代昂贵的仿真计算。
_Avoid_: CNN, predictor

**Supervised baseline**:
A surrogate model trained with field-label error only, used as the reference point for judging whether physics residuals improve the result; it is not eligible as the project's final model even when its field error is lowest. 中文：只用场标签误差训练得到的替代模型，用来作为判断物理残差是否带来改进的基准；即使场误差最低，也不能作为本项目最终模型。
_Avoid_: Final model, physics-informed model, untrained comparison

**Physics-informed surrogate model**:
A surrogate model trained with both field-label supervision and a nonzero physics residual term, required for final model selection in this project. 中文：同时使用场标签监督和非零物理残差项训练的替代模型，是本项目最终模型选择的必要条件。
_Avoid_: Supervised baseline, data-only model, residual-only model

**Final model candidate**:
A physics-informed surrogate model whose relative field error is competitive and whose physics residual is not materially worse than the supervised baseline. 中文：满足物理信息训练条件的最终候选替代模型；它的相对场误差应有竞争力，物理残差不能明显差于监督基线。
_Avoid_: Supervised baseline winner, lowest-median-only model, data-only final model

**Training-side channel standardization**:
A reversible training-only scaling of each exported field channel using dataset-level statistics, leaving the HDF5 field values in their original FDTD scale. 中文：训练侧按整份数据集的统计量对每个导出场通道做可逆标准化，HDF5 中的场值仍保持原始 FDTD 尺度。
_Avoid_: Source amplitude normalization, per-sample normalization, HDF5 rescaling

**Training run**:
One invocation of the training CLI with one resolved training config, producing a unique, non-overwritten record of its model checkpoints, per-epoch metrics, summary, and plots. 中文：一次训练命令执行及其配置解析后的完整结果记录；每次 training run 都必须唯一保存，不能覆盖旧结果。
_Avoid_: Experiment, training session, reusable output slot

**Parameter-held-out split**:
A train/validation/test split that withholds selected source or lens parameter ranges to evaluate surrogate-model generalization beyond random row-level separation. 中文：按光源或透镜参数范围留出训练、验证和测试集合，用来评估替代模型在随机逐行切分之外的泛化能力。
_Avoid_: Pure random split, row-only split

**Physics residual**:
The mismatch obtained when a predicted steady-state complex field is substituted back into the governing Maxwell equations. 中文：把模型预测的复数稳态场代回 Maxwell 方程后得到的方程不满足程度。
_Avoid_: Data loss, label error, visual error

**Relative field error**:
A scale-normalized field-prediction error computed as the full-field L2 error divided by the full-field L2 norm of the target across all exported field channels. 中文：在所有导出场通道上计算全场 L2 误差，并除以目标场全场 L2 范数得到的归一化场预测误差，用作论文和汇报中的主比较指标。
_Avoid_: Accuracy, classification score, raw RMSE

**Full-domain physics residual**:
A physics residual evaluated over the whole exported monitor region before any clean-interior masking is applied. 中文：在导出的整个监视区域上计算的物理残差，暂不排除光源附近、材料边界或区域边缘。
_Avoid_: Masked residual, clean-interior residual

**Masked physics residual**:
A physics residual evaluated only on selected grid points that are valid for the intended Maxwell-equation check. 中文：只在经过掩膜筛选后的网格点上计算的物理残差，用于避免把源平面、监视区域边缘或材料界面附近的离散误差混入同一个平均值。
_Avoid_: Full-domain residual, unmasked residual

**Clean-interior region**:
The subset of an exported monitor region that keeps the full-domain scope but excludes source-plane neighborhoods, monitor-region edges, and material-interface bands before evaluating a masked physics residual. 中文：用于 masked physics residual 的干净内部区域；它保留 full-domain 的整体范围，但排除光源平面附近、监视区域边缘以及材料界面带。
_Avoid_: Whole monitor region, after-lens monitor, focal-region monitor

**Maxwell curl residual**:
A first-order physics residual that checks the coupled curl relationships among the predicted `Hx`, `Hy`, and `Ez` steady-state complex fields. 中文：一种一阶物理残差，用来检查预测的 `Hx`、`Hy` 与 `Ez` 复数稳态场之间的旋度耦合关系。
_Avoid_: Ez-only residual, Helmholtz-only residual

**Normalized training units**:
The training-side unit convention that keeps the FDTD dataset's micrometer coordinate scale and Meep-style normalized frequency/permittivity values when evaluating physics residuals. 中文：训练侧计算物理残差时沿用 FDTD dataset 的微米坐标尺度以及 Meep 风格的归一化频率和介电常数，不切换到 SI 单位。
_Avoid_: SI residual units, absolute permittivity constants
