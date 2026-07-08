# 用物理单位配置 clean-interior 掩膜宽度

clean-interior 掩膜的排除宽度以微米单位给出，而非网格像素数。项目已经用微米定义仿真几何、光源位置、波长、口径、PML 厚度与监视区域，因此把 `edge_exclusion_um`、`source_exclusion_um` 与 `interface_exclusion_um` 也配置成微米，可使 masked physics residual 的语义在 `resolution` 变化时保持稳定。
