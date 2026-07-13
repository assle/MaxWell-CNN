# 降低单样本 FDTD 生成时间的调研

## 目的

十三柱透镜数据集(ADR-0019)正式生成前,实测单样本生成耗时过长,需对照一手来源
找出降低时间的可靠方法。本文不落代码,只给出方法、依据与优先级,供后续确认方案。

## 背景:时间花在哪里

用调试配置 `configs/debug/thirteen_pillar_small.yaml`(分辨率 30、仿真时间 50)跑单样本,
Meep(本项目的 FDTD 仿真软件,开源库)日志显示:

- `time for set_epsilon = 76.4096 s` —— 把材料分布写入网格这一步花了 76 秒。
- `run 0 finished at t = 50.0 (3000 timesteps)` —— 真正的电磁波传播只花了约 5 秒。
- 总耗时 `Elapsed run time = 81.4201 s`。

> 名词解释:
> - **FDTD(时域有限差分)**:把空间切成方格、按时间一步步算电磁波传播的数值仿真方法。
> - **Meep**:本项目用的开源 FDTD 仿真库,核心用 C++ 写,Python 调用。
> - **介电常数(epsilon)**:描述材料对电场响应的量;空气≈1,透镜材料=2.4964。本项目的"材料图"就是每个网格点的这个值。
> - **set_epsilon**:Meep 内部"把材料分布写入网格"的步骤。
> - **分辨率(resolution)**:每微米多少个网格点;越高越准但越慢。

也就是说,**94% 的时间不是在算物理,而是在搭材料网格**。根因在
`src/maxwell_fdtd/meep_backend.py:33`:代码传了空几何 `geometry=[]` 和一个 Python
材料函数 `epsilon_func`。Meep 对约 18 万个网格点逐个"回调"这段 Python
(每次还要构造数组、跑 `thirteen_pillar_mask` 判定),所以慢。

## 方法与依据

### 方法 1(首要,收益最大):把"逐点 Python 材料函数"换成"Meep 内置几何对象"

- **现状**:`src/maxwell_fdtd/meep_backend.py:80-87` 用 `geometry=[]` + `epsilon_func`,
  Meep 每个网格点都回调一次 Python。
- **一手依据**:Meep 官方文档 [Subpixel Smoothing](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/)
  "Enabling Averaging for Material Function" 一节明确说:对用户自定义材料函数,
  亚像素平滑"由于底层 C++ 例程对 Python 材料函数的回调(tends to be slow due to ...
  callbacks from the low-level C++ routines and the Python-defined material functions)"
  而变慢,因此默认对材料函数关闭。这直接解释了 76 秒的来源。
- **改法**:十三柱每根都是一个轴对齐矩形(固定 x 区间 + 居中的 y 宽度,
  见 `src/maxwell_fdtd/lens.py:94-101`),正好能直接建成 Meep 的 Block(长方体)对象,
  材质设为透镜介电常数 2.4964,背景默认空气。把这些 Block 放进 `geometry=[...]`,
  去掉 `epsilon_func`。Meep 官方 [Python User Interface](https://meep.readthedocs.io/en/latest/Python_User_Interface/)
  确认 Simulation 构造器有 `geometry` 参数,且 `eps_averaging=True` 是默认值。
- **效果**:Meep 用 C++ 直接构建这些形状,且自动启用亚像素平滑,
  `set_epsilon` 预计从 76 秒降到亚秒级。
- **代价/注意**:柱子边缘会从"非此即彼的二值采样"变成"按边界在像素内占比做加权平均"
  (即亚像素平滑),材料图和场在边缘略有变化,但物理上更准、收敛更快。
  这是一个语义变化,需确认可接受(等同于上次讨论的"是否允许亚像素级差异")。

> 名词解释:
> - **几何对象(GeometricObject / Block)**:Meep 内置的形状(长方体 Block、棱柱 Prism、球等),用 C++ 直接处理,快。
> - **亚像素平滑(subpixel smoothing / averaging)**:材料边界落在网格点中间时,不简单取"非此即彼",而是按边界在像素里占的比例加权平均,结果更准。
> - **回调(callback)**:Meep 核心(C++)每算一个点就回头调用一次 Python 函数,这个来回很慢。

### 方法 2:用多进程同时跑多个样本(`--workers`)

- **现状**:批量生成已支持 `--workers N`(`src/maxwell_fdtd/generate_batch.py` 用
  Python `ProcessPoolExecutor`),把不同样本分到多个进程并行。
- **一手依据**:项目源码 `generate_batch.py`;Meep 官方 [Parallel Meep](https://meep.readthedocs.io/en/latest/Parallel_Meep/)
  说明 Meep 也支持 MPI(多进程并行标准)多核并行,但建议"不要用超过物理核心数的进程"。
- **效果**:不降低单个样本时间,但把总吞吐翻 N 倍(N=物理核心数)。
- **注意**:样本级并行(不同样本各占一进程)比"单样本内 MPI 并行"更简单,对本项目这种
  小尺寸 2D 例子更划算;每个进程都要一份内存。

### 方法 3:降低分辨率(用精度换速度)

- **现状**:ADR-0019 把分辨率固定为 80。像素数与分辨率平方成正比,时间步数与分辨率成正比,
  所以分辨率同时影响"建网格"和"跑波"两段。
- **效果**:降到 40 大约能让像素数减为 1/4、时间步减半,总时间显著下降。
- **代价**:偏离 ADR-0019 既定参数,精度下降。若方法 1 已消除建网格瓶颈,通常不必动分辨率。

### 方法 4:缩短仿真时间或改用收敛判据提前停止

- **现状**:`src/maxwell_fdtd/meep_backend.py` 用 `simulation.run(until=simulation_time)`
  跑固定时间(完整配置 200)。连续波稳态提取在场稳定后即可停。
- **效果**:在保证稳态收敛的前提下缩短时间,能减少"跑波"开销。
- **代价**:停太早场没稳定、结果不准;需要收敛判据,实现更复杂。方法 1 后"跑波"本就只占小头,收益有限。

### 附:亚像素平滑的运行时成本

Meep 官方 [Subpixel Smoothing](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/)
"Impact on Runtime Performance" 一节指出:启用亚像素平滑会多占内存、并让"跑波"每步稍慢
(因要多存和处理各向异性张量)。但本项目瓶颈在建网格,这点开销远小于方法 1 的节省。
若将来"跑波"成为瓶颈,可设 `eps_averaging=False` 换回速度,代价是阶梯效应、精度下降。

> 名词解释:**阶梯效应(staircasing)**:用方格网格表示精确边界时,边界呈锯齿状台阶。

## 结论与建议

1. **优先做方法 1**(Python 材料函数 → Meep 几何对象):这是根因修复,预计把单样本
   建网格从 76 秒降到亚秒级,整体时间从 81 秒降到几秒量级(调试配置)。
2. **叠加方法 2**(`--workers`):做样本级并行,把 100 样本总时间再按核心数成倍缩短。
3. 方法 3、4 视需要而定;方法 1 落地后通常不必动分辨率和仿真时间。
4. 方法 1 会带来边缘亚像素平滑的语义变化,需先确认可接受,再实施。

## 来源

- Meep 官方文档 — Subpixel Smoothing: https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/
- Meep 官方文档 — Python User Interface: https://meep.readthedocs.io/en/latest/Python_User_Interface/
- Meep 官方文档 — Parallel Meep: https://meep.readthedocs.io/en/latest/Parallel_Meep/
- 项目源码:`src/maxwell_fdtd/meep_backend.py`、`src/maxwell_fdtd/lens.py`、`src/maxwell_fdtd/generate_batch.py`
- 项目配置:`configs/debug/thirteen_pillar_small.yaml`、`configs/thirteen_pillar_lens.yaml`
- ADR-0019(`docs/adr/0019-use-a-parameterized-thirteen-pillar-lens-family.md`)
- Meep 版本:1.33.0(`mamba run -n maxwell-fdtd python -c "import meep;print(meep.__version__)"`)
