# 把稳态复场导出到 HDF5

仿真样本导出为包含 epsilon 与稳态复场（steady-state complex field）数据的 HDF5 文件，复数场以实值的实部/虚部通道表示。这样生成的样本可在 FDTD 环境与训练环境之间移植，同时保留替代模型所需的相位信息。
