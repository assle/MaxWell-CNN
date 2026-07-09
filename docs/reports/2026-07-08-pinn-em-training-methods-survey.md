# 近年 PINN / 电磁代理模型训练方法调研

## 目的

为 MaxWell-CNN 下一阶段实验方向提供文献依据。核心问题：近年做 FDTD / Maxwell 代理的论文，
**实际训练方法**是什么？尤其是预测目标、损失、架构、优化器、数据切分与精度。

## 方法

通过 arXiv API + `paper-search-mcp`（`read_arxiv_paper` 抓全文）检索 2023–2025 年论文，
筛选与本项目（2D TMz、稳态复场、透镜散射、U-Net + Maxwell curl 残差）最相关的 7 篇，
逐篇提取训练方法。仅依据论文摘要与正文，未复核全文图表细节。

## 逐篇训练方法

| arXiv | 类型 | 预测目标 | 损失 | 架构 | 优化/训练 | 数据/切分 | 精度 |
|---|---|---|---|---|---|---|---|
| 2406.17810 PIC2O-Sim | 数据代理(时域) | 未来 T 步光场 E₁:T（自回归 rollout） | 逐帧归一化 L2：‖pred-tgt‖₂/‖tgt‖₂ | 神经算子 + ε 自适应动态卷积(DPAConv) + 因果感受野 | Adam, lr 2e-3, cosine→1e-5 | 按器件切(20 train/5 test); 15–20 px/波长 | FNO 基线 train 0.035 / test 0.122(N-L2Norm)；自研低 51% |
| 2404.09794 散射场 PINN | 纯 PINN(Helmholtz) | 散射场 u_sct，重建 u=u_sct+χ·u_inc | PDE 残差(主) + 边界 | MLP + Fourier feature | Adam, 50000 步; 讨论 NTK 加权/SA-PINN | 无 FDTD 数据, 解析参考 | 相对误差 0.018–0.1(随波数) |
| 2411.18733 复值 DeepONet | 数据代理(频域) | 散射场(incident→scattered 映射) | 复值 real+imag L2; PEC 边界写入损失 | 复值 DeepONet, CReLU | Adam, poly LR 1e-3→1e-5, 10万 epoch | 6 分量; 主动采样频率 | 相对 L2; **泛化到未见入射角** |
| 2302.01934 FDO 逆向设计 | 数据代理(频域) | 散射场(几何→场) | 相对 L2 | 改进 FNO | AdamW, one-cycle, batch 32, 100 epoch | 2D 随机散射体, 变数据量 | FNO vs U-Net 数据效率对比 |
| 2407.20833 间断介质 PINN | 纯 PINN(Maxwell) | 场(坐标→场) | PDE 残差 + 边界 + 数据 | Fourier-Feature PINN | Adam 1000 + L-BFGS 2000+2000; Heaviside 延续 a=100→400 | level-set 表示界面 | 定性对比 FEM |
| 2409.03536 FF-PINN 非光滑 | 纯 PINN(时域波) | 场(坐标→场) | PDE 残差; 吸收边界作软正则 | Fourier-Feature PINN(高斯/拉普拉斯/均匀) | SGD; 训练 epoch 对小散射/反射波关键 | Marmousi/Overthrust 非光滑 | 定性 |
| 2504.12144 Maxwell 收敛 | 纯 PINN(时域) | 场 | PDE 残差 | MLP | — | — | 诊断: PINN 在 Maxwell 上收敛困难, 与紧致格式对比 |

## 跨论文训练方法模式

1. **两类范式分明**：
   - **纯 PINN 解算器**（2404.09794 / 2407.20833 / 2409.03536 / 2504.12144）：物理残差是主损失，几乎不用 FDTD 数据，
     靠坐标→场。普遍受**谱偏置**折磨，靠 Fourier feature / NTK 加权 / SA-PINN / L-BFGS 精修缓解。
   - **数据驱动代理**（2406.17810 / 2411.18733 / 2302.01934）：用 FDTD 生成真值，数据损失（相对 L2）为主。
     **本项目属于这一类**（有 FDTD 数据 + 相对场误差指标），但额外挂了物理残差损失（混合）。

2. **数据代理的损失 = 相对 L2**：PIC2O 的 N-L2Norm 与本项目 `relative_field_error` **定义一致**。
   其 FNO 基线 test 误差 0.122（12%），与本项目 test 11–14% **同一量级**--本项目并不异常差。

3. **最重磅：SOTA FDTD 代理放弃物理残差损失**。PIC2O-Sim 明确把 Maxwell 物理烘焙进**架构**
   （因果感受野 + ε 自适应卷积），而**不用** Maxwell 残差损失；并指出 MaxwellNet/WaveYNet 那种
   "U-Net + Maxwell 残差损失"是旧路线。文献信号：**对数据丰富的代理，架构内嵌物理 > 损失内嵌物理**。

4. **神经算子 / 复值网络主导**：FNO、DeepONet 在波动/Maxwell 代理上压过 U-Net；
   复值场用复值网络（CReLU）而非拆 6 个实通道（2411.18733）。

5. **散射场表述被反复验证**：纯 PINN（2404.09794 的 u=u_sct+χ·u_inc）和数据代理（2411.18733 的
   incident→scattered 映射）都用"入射 + 散射"拆分来降低学习难度、缓解谱偏置。

6. **外推入射角有先例**：2411.18733 明确报告 DeepONet **泛化到未见入射角**--这是与本项目
   ≥60° 外推最接近的类比，说明换架构后外推并非无解。

7. **优化器**：Adam 通用；纯 PINN 常 Adam→L-BFGS 精修 + 界面/频率延续课程；数据代理用
   cosine/one-cycle/polynomial 衰减。

## 对 MaxWell-CNN 的含义

- **"PINN 能到 90%+"是误区**：同类数据代理在泛化切分上 test 相对误差普遍 ~12%，本项目 11–14% 属正常。
  内插(val)已 ~9–10%，即"~90% 量级"。目标应从"追 90%"转为"把外推 p90 / Hx 尾部压下去"。
- **当前主线（扫 lambda_physics）文献支持最弱**：SOTA 已转向架构内嵌物理。继续细扫 full/masked
  lambda 收益有限（与本项目消融报告结论一致）。
- **文献支持的优先级**（高→低）：
  1. 散射场表述（2404.09794 / 2411.18733）--本项目 `input_channels.py` 已有解析入射场，改动小。
  2. 换神经算子 + 复值（2302.01934 / 2411.18733 / 2406.17810）--治谱偏置与高频，利外推。
  3. Fourier-feature 输入编码（2407.20833 / 2409.03536）--治 λ=0.95 高频 + 透镜界面间断。
  4. 物理残差损失（若保留）须先修"标尺"（真值残差 1.64≠0），并参考 NTK/SA-PINN 自适应加权，
     而非手扫 lambda。

## 参考

- arXiv:2406.17810 PIC2O-Sim (Ma et al., 2024)
- arXiv:2404.09794 Taper-based scattering formulation PINN (Dörfler et al., 2024)
- arXiv:2411.18733 Complex-valued DeepONet for 3D Maxwell (Jiang et al., 2024)
- arXiv:2302.01934 Neural operator surrogate for EM inverse design (Augenstein et al., 2023)
- arXiv:2407.20833 PINN in discontinuous media (Nohra & Dufour, 2024)
- arXiv:2409.03536 Fourier-feature PINN nonsmooth media (Ding et al., 2024)
- arXiv:2504.12144 PINNs for Maxwell: convergence issues (Shaviner et al., 2025)

检索方式：arXiv API（`export.arxiv.org/api/query`）+ paper-search-mcp 的 `search_openalex` / `read_arxiv_paper`。
全文存于 `/tmp/papers/`，摘要见各 arXiv 页面。
