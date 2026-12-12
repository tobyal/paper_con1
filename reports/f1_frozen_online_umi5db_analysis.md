# F1 补充结果分析：UMa→UMi 5 dB 在线流 `Frozen` 组逐批次因果 MSE 对照

## 1. 实验条件与一致性核验

- **脚本**：[final_02c_f1_frozen_online_curve.py](file:///e:/0_antigravity_projects/paper_con1/experiments/final_02c_f1_frozen_online_curve.py)（不修改任何模型结构、超参配置或既有 F1 实验结果文件）。
- **推理条件**：完全沿用原 F1 `UMa→UMi 5 dB`（`rep=0`）设置——`data/umi_f3_online_5db_rep0.h5`（4,000 帧、`batch_size=32`、共 125 批次）、`init0` 离线预训练权重（`udd_v2_uma_to_umi_init0.pt` 与 `neural_em_uma_to_umi_init0.pt`）、固定 `num_em_iters=2`、相同导频与 BF16 推理；冻结 `T1` 和 `T2` 全部参数，仅执行前向推理。
- **首批次一致性验证**：`Frozen` 第 0 批次实测 `T1 = 0.031745`、`T2 = 0.012377`，与已有 [f1_causal_curves.json](file:///e:/0_antigravity_projects/paper_con1/runs/final_f1_feedback/f1_causal_curves.json) 中 A/B/C 三组第 0 批次完全一致（误差 `< 1e-5`）。
- **新增数据与图像**：
  - 逐批次原始数据（125 批，含 `Frozen / A / B / C`）：[f1_frozen_online_umi5db_per_batch.csv](file:///e:/0_antigravity_projects/paper_con1/runs/final_f1_feedback/f1_frozen_online_umi5db_per_batch.csv)
  - 统计汇总表：[f1_frozen_online_umi5db_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/final_f1_feedback/f1_frozen_online_umi5db_summary.csv)
  - 曲线 JSON：[f1_frozen_online_umi5db_curve.json](file:///e:/0_antigravity_projects/paper_con1/runs/final_f1_feedback/f1_frozen_online_umi5db_curve.json)
  - 并排双子图（统一 `w=8` 因果滑动平均）：[final_fig1c_f1_umi5db_causal_t1_t2_with_frozen.png](file:///e:/0_antigravity_projects/paper_con1/reports/final_figures/final_fig1c_f1_umi5db_causal_t1_t2_with_frozen.png)

---

## 2. 全程平均因果 MSE 与末段稳态对比（4,000 帧 / 125 批次，`rep=0`）

| 组别 | `T1` 全程平均 Causal MSE | `T1` 相对 `Frozen` | `T1` 末段 20 批均值 | `T2` 全程平均 Causal MSE | `T2` 相对 `Frozen` | `T2` 末段 20 批均值 |
|---|---:|---:|---:|---:|---:|---:|
| **`Frozen` (无更新)** | 0.032229 | — | 0.032522 | 0.012085 | — | 0.011975 |
| `A. Independent` (`T1 → R_T1`) | 0.032281 | +0.16% | 0.035585 (+9.42%) | 0.010711 | -11.37% | 0.011233 (-6.20%) |
| `B. Symbol-Assisted` (`T2 → R_T2`) | 0.031863 | -1.14% | 0.035422 (+8.92%) | 0.010789 | -10.72% | 0.011469 (-4.23%) |
| **`C. Refinement-Assisted` (`T2 → Hybrid`)** | **0.021455** | **-33.43%** | **0.019787 (-39.16%)** | **0.009023** | **-25.34%** | **0.008677 (-27.54%)** |

![UMa→UMi 5 dB 在线流 T1 与 T2 逐批次因果 MSE（含 Frozen 基准）](file:///e:/0_antigravity_projects/paper_con1/reports/final_figures/final_fig1c_f1_umi5db_causal_t1_t2_with_frozen.png)

---

## 3. 简要结果分析

1. **纯导频估计器 `T1`（子图 a）**：
   - `Frozen` 曲线在 `~0.030–0.035` 区间随信道样本自然波动（全程均值 `0.032229`），提供了无漂移的动态参考基线。
   - `A` 和 `B` 两条纯判决反馈曲线在前 ~1,000 帧短暂低于 `Frozen`（最低约 `0.027`），但在 5 dB 强噪声下因 $Y/\hat{X}$ 目标方差过高，约在 **2,300 帧后反超 `Frozen` 发生负迁移**，至末段 20 批恶化至 `0.0354–0.0356`（比不更新还高出 **+8.9% 至 +9.4%**），且 `B` 相比 `A` 的改善微弱（全程均值仅差 `1.3%`）。
   - `C` 在前 ~1,000 帧内迅速下降并在剩余 3,000 帧中稳定维持在 `~0.020` 附近，全程平均 MSE 较 `Frozen` 降低 **-33.43%**，末段 20 批较 `Frozen` 降低 **-39.16%**（较 `A/B` 降低 **-44.2% 至 -44.4%**），未出现后期漂移。
2. **全帧精修器 `T2`（子图 b，所有组 `T2` 权重均保持冻结）**：
   - 尽管 `T2` 参数全程冻结，`A/B` 中 `T1` 后期向上漂移仍直接传导至 `T2`，使 `A/B` 的 `T2` 曲线在 1,000 帧触底（`~0.0094`）后持续回升至末段 `0.0112–0.0115`，逐渐逼近 `Frozen`（`0.0120`）。
   - `C` 通过稳定适应后的 `T1` 为冻结 `T2` 持续提供高质量初值，使 `T2` 全程稳定保持在 `~0.0085–0.0092`，全程平均 MSE 较 `Frozen` 降低 **-25.34%**、末段降低 **-27.54%**，直观证实了“低方差连续精修监督改善 `T1` → 改善后的 `T1` 持续反哺 `T2`”的双向闭环增益。
