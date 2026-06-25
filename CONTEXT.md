# MaxWell-CNN

MaxWell-CNN generates electromagnetic simulation datasets for lens-field surrogate modeling. This context defines the project language used when discussing simulation cases, lens geometry, field exports, and downstream model training.

## Language

**FDTD dataset**:
A collection of electromagnetic field simulations generated with finite-difference time-domain methods for downstream surrogate-model training. 中文：用于训练替代模型的一组 FDTD 电磁仿真数据。
_Avoid_: Raw data, examples

**Simulation case**:
One fully specified FDTD run, including geometry, materials, source condition, monitor region, and exported fields. 中文：一个完整定义的单次仿真样本，包含几何、材料、光源、监视区域和导出场。
_Avoid_: Sample, scene, run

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
The source propagation angle in degrees, measured relative to the main `+x` propagation direction, with positive angles rotating from `+x` toward `+y`. 中文：入射光相对主传播方向 `+x` 的偏转角，单位为度；正角度表示从 `+x` 朝 `+y` 方向逆时针偏转。
_Avoid_: Rotation, source tilt

**Incident-angle input encoding**:
The training-side representation that derives `sin(angle)` and `cos(angle)` maps from the stored `incident_angle_deg` value for each simulation case. 中文：训练侧从 HDF5 中保存的 `incident_angle_deg` 派生出的入射角输入编码，推荐使用 `sin(angle)` 和 `cos(angle)` 两张 map，而不是直接使用角度值 map。
_Avoid_: Raw angle map, rotation feature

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
The complex-valued field response sampled after the continuous-wave simulation has reached its configured extraction time. 中文：连续波仿真达到设定提取时间后采样得到的复数稳态场响应。
_Avoid_: Snapshot, raw time series

**Field channel**:
One exported real-valued slice derived from a physical field component, such as the real or imaginary part of `Hx`, `Hy`, or `Ez`. 中文：由物理场分量拆出的一个实值导出通道，例如 `Hx`、`Hy` 或 `Ez` 的实部或虚部。
_Avoid_: Feature map, tensor channel

**Field channel order**:
The stable HDF5 channel contract for exported steady-state complex fields: `hx_real`, `hx_imag`, `hy_real`, `hy_imag`, `ez_real`, `ez_imag`. 中文：导出稳态复场在 HDF5 中固定使用的通道顺序，是训练和可视化代码共同依赖的数据契约。
_Avoid_: Arbitrary channel order, component list

**Columnar HDF5 parameter group**:
An HDF5 group that stores per-case scalar parameters as one dataset per parameter, each shaped `[N]`. 中文：按列存储仿真样本标量参数的 HDF5 group，每个参数对应一个 `[N]` dataset，例如 `/lens_params/aperture_um`。
_Avoid_: JSON metadata blob, mixed attribute group

**HDF5 schema attribute**:
A file-level HDF5 attribute used for schema-wide constants that apply to every simulation case in the file, such as `coordinate_unit`, `backend`, `simulation_dim`, `polarization`, and `field_component_order`. 中文：用于记录整份文件都相同的数据契约常量的 HDF5 文件级 attribute，不用于存储逐样本变化的参数。
_Avoid_: Per-case parameter, JSON parameter blob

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
