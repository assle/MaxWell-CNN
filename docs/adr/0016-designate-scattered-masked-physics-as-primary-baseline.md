# 指定 scattered + masked physics（λ=1e-4）为 primary baseline

A/B 实验（issue #26 / `docs/reports/2026-07-09-scattered-target-masked-physics-ab.md`）在角度相位坡度修正后的 FDTD dataset 上测得：scattered 预测目标配合 masked Maxwell curl 物理损失（λ=1e-4）在 ≥60° 外推 test 上 `relative_field_error_median` = 0.376，优于总场监督基线（total、λ=0）的 0.418、也优于 scattered λ=0 的 0.514；1e-4 较 3e-4 尾部更稳（p90 0.553 vs 0.647）。散射场目标的净收益**条件性成立**——须配合物理约束，单独（λ=0）外推劣于总场。

决定：将 `train_unet_heprior_scattered_lmasked_1e-4.yaml`（scattered 目标、masked curl、λ=1e-4）定为后续实验的 **primary baseline**；`train_unet_heprior_lphys_0.yaml`（total、λ=0）降为 **supervised baseline**（历史对照，引用时带全名）。选 1e-4 而非 3e-4 因尾部更稳；基线须同时锁定预测目标与物理权重（目标 × 物理交互显著：物理救散射外推、对总场有害）。稳健性由后续 PRD（denser-angle 数据集 v2 + 3-seed 巩固）确认；本 ADR 先记录决定，确认后更新实施状态。关联 ADR-0015（散射场预测目标）。
