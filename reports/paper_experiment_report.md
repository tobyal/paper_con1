# 论文补充实验报告：帧内精修与帧间在线学习的双向闭环验证（E1–E9）

> **核心研究论点**：**帧内信道精修（T2: FullFrameNeuralEMNet）与帧间无标签在线学习（T1: UnifiedDDNetV2 + FastAutoGate），通过自生成监督信息形成相互促进的闭环。**
> **统一方法与评测协议**：
> - 所有对比均在 **严格复数 MSE（NMSE）** $\mathbb{E}[|H - \hat{H}|^2]$ 尺度下完成（核查并修正了 ChannelMAE 官方代码 `online_ttt_v3.py` 实虚堆叠 MSE $= 0.5\times$ 复数 MSE 与 `baselines.py` $1.0\times$ 复数 MSE 的尺度差异）。
> - 严格区分 **Track 1（纯导频推理 $\hat{H}(\hat{H}_p)$）** 与 **Track 2（合法全帧接收信号推理 $\hat{H}(Y, X_p)$）**；所有在线阶段严格遵守**无真实标签、无额外导频、先推理后更新**原则。
> - 锁定单套统一固定超参 **`FastAutoGate v2`**（`[3,10]` 任务对齐导频掩码 + 0–12 dB 噪声注入 + SNR 自适应贝叶斯方差比 `T2→T1` 监督融合 $\alpha(\sigma^2)=\frac{(\sigma^2)^2}{(\sigma^2)^2+0.18^2}$ + 置信度门控 `conf_gate=0.68 / t2_conf_gate=0.86` + 去偏 3-Sigma 内点门控 + 物理导频漂移自动门控 `|Δρ_t|>0.035`），且在全部 E2/E4/E5/E7/E8/E9 评测中**固定推理迭代次数 `num_em_iters = 2`**，彻底解耦模型更新策略与推理计算量。
> - **F1–F3 最终升级说明**：针对本文 E2、E3、E7 中“符号恢复 vs 连续精修解耦”、“辅助学习零混杂控制”、“官方 TensorFlow 原始基线（`ReconMAE` 206k、`HA03` LabelPilot +100% 导频、`DnCNN` 自监督去噪）”、“3 套独立离线初始化 × 3 条独立在线流”及“RT2 130 个严格零重叠未见 CIR 测试集与 LDPC 原始错误计数”，均已在最终补充验证报告 [final_verification_report.md](file:///e:/0_antigravity_projects/paper_con1/reports/final_verification_report.md) 中完成最终论证闭环；本文的 E4–E6、E8–E9 已采用完全一致的 `FastAutoGate v2` 配置，直接复用。

---

## E1. Motivation：研究问题验证（对应 Seed Paper Figure 6）

- **实验目的**：验证无线环境动态漂移导致预训练信道估计器性能大幅退化，并量化“信道估计 MSE → 符号恢复 SER → 自生成伪信道监督误差”之间的传导链，验证 T2 帧内精修对提升在线监督质量的直接作用。
- **已有结果与新增实验**：复用 `Exp 01/02/04` 的源域预训练权重，新增 [paper_01_e1_e6_motivation_offline.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_01_e1_e6_motivation_offline.py)，在源域（RT4、UMa）与目标域（RT2、UMi 30 m/s、TDL-C 1000ns 30 m/s）上逐信噪比系统量化了信道 MSE、数据符号 SER 及原始/3-Sigma 门控超额监督误差。
- **实验对照及结果**（[e1_supervision_quality.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e1_e6/e1_supervision_quality.csv)）：

| 源域 → 评测域 | 预训练模型（未在线更新） | 10 dB MSE | 10 dB 数据 SER | 15 dB MSE | 15 dB 数据 SER | 15 dB 原始超额监督误差 |
|---|---|---:|---:|---:|---:|---:|
| `RT4 → RT4` (源域) | `ChannelMAE_Pretrained` | 0.00683 | 1.11% | 0.00455 | 0.55% | +0.00062 |
| `RT4 → RT4` (源域) | `Ours_T1_Pretrained` | 0.00170 | 0.93% | 0.00071 | 0.34% | +0.00000 |
| `RT4 → RT4` (源域) | `Ours_T2_Pretrained (2-Iter)` | **0.00058** | **0.91%** | **0.00024** | **0.34%** | **0.00000** |
| `RT4 → RT2` (目标域) | `ChannelMAE_Pretrained` | 0.01920 | 5.96% | 0.01703 | 3.20% | +0.00573 |
| `RT4 → RT2` (目标域) | `Ours_T1_Pretrained` | 0.00350 | 5.05% | 0.00170 | 2.13% | -0.00047* |
| `RT4 → RT2` (目标域) | `Ours_T2_Pretrained (2-Iter)` | **0.00135** | **5.00%** | **0.00054** | **2.12%** | -0.00048* |
| `UMa → UMa` (源域) | `Ours_T1 / Ours_T2 (2-Iter)` | 0.00545 / 0.00169 | 4.29% / 4.16% | 0.00219 / 0.00060 | 1.25% / 1.20% | -0.00032 / -0.00037* |
| `UMa → UMi` (目标域) | `ChannelMAE_Pretrained` | 0.02096 | 4.49% | 0.01594 | 1.60% | +0.00067 |
| `UMa → UMi` (目标域) | `Ours_T1_Pretrained` | 0.01881 | 4.42% | 0.01013 | 1.45% | +0.00024 |
| `UMa → UMi` (目标域) | `Ours_T2_Pretrained (2-Iter)` | **0.00372** | **3.98%** | **0.00137** | **1.24%** | -0.00016* |
| `UMa → TDL-C` (强 OOD) | `ChannelMAE_Pretrained` | 0.04257 | 8.50% | 0.03662 | 4.12% | +0.00527 |
| `UMa → TDL-C` (强 OOD) | `Ours_T1_Pretrained` | 0.03703 | 8.37% | 0.02117 | 3.40% | +0.00255 |
| `UMa → TDL-C` (强 OOD) | `Ours_T2_Pretrained (2-Iter)` | **0.01092** | **7.28%** | **0.00429** | **2.61%** | **+0.00049** |

*\*注：当信道估计较准时，硬判决 `Y/x_hard` 的剩余错误主要由噪声恰好指向错误星座点引起，因 ML 截断噪声尾导致 $\mathbb{E}[|Y/\hat{X}-H|^2] < \sigma^2$（微负超额值），但仍包含符号翻转偏置；而在严重失配（如 `ChannelMAE` 或 `TDL-C`）下，信道相位误差主导判决错误，使原始超额监督误差呈显著正爆炸（`+0.00573`、`+0.00527`）。*

![E1 域漂移退化与 T2 中间监督质量提升](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig1_e1_motivation.png)

- **能够支持的研究论点**：
  1. 动态环境切换使预训练纯导频估计器剧烈退化（`UMa → UMi → TDL-C` 在 15 dB 下 `Ours_T1` 从 `0.00219` 恶化 4.6× 至 `0.01013`、再恶化 9.7× 至 `0.02117`）。
  2. 退化的信道估计直接推高在线符号误判率与超额监督误差，而帧内精修 `T2` 可在**零在线更新前**即把 `UMi / TDL-C` 信道 MSE 压低 **5–7×**，并显著降低数据符号 SER（`TDL-C 15 dB`: `3.40% → 2.61%`，超额误差降 **5.2×**），同时提供方差比 `Y/x_hard` 低 **40× 以上**的连续信道估计 $\hat{H}_{T2}$。
- **尚存局限**：在 10–15 dB QPSK 轻度漂移下，由于 QPSK 星座间距极大，T1 与 T2 在**硬判决 SER** 上的绝对差值较小（`5.05%` vs `5.00%`）；T2 对在线监督质量的决定性优势主要体现在连续低方差信道目标 $\hat{H}_{T2}$（见 E2 的 5 dB 实验）及强失配/高阶调制场景。

---

## E2. Key Insight：帧内估计与帧间学习的双向协同（对应 Seed Paper Figure 7 — 核心实验）

- **实验目的**：通过 4 组严格受控对照（相同初始化、相同数据流、相同更新预算、相同 3-Sigma/置信度规则、**固定 `num_em_iters = 2`**），隔离并检验闭环中每一条反馈路径的实际作用：`T2 → 在线监督`、`在线监督 → T1`、`T1 → T2`、以及 `T2 自适应更新 → 完整闭环`。
- **已有结果与新增实验**：全新实现 [paper_02_e2_key_insight.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_02_e2_key_insight.py)，在 `RT4→RT2`、`UMa→UMi`、`UMa→TDL-C` 及 `UMa→UMi (5 dB 在线流)` 4 个场景上各进行 **3-Seed 独立重复（42, 100, 2026）**，同时记录完整因果在线曲线与 held-out 评估。
- **实验对照及结果**（3-Seed Mean ± Std，固定 `num_em_iters = 2`，[e2_eval_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e2_key_insight/e2_eval_results.csv)、[e2_online_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e2_key_insight/e2_online_summary.csv)）：

| 场景 | 对照组 | 估计器 | 5 dB | 10 dB | 15 dB | 20 dB | 在线累计 AUC (T1 / T2) | 监督 SER |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`UMi 5 dB 在线`** | `Frozen` | T1 / T2 | 0.03262 / 0.01259 | 0.01881 / 0.00372 | 0.01013 / 0.00137 | 0.00578 / 0.00080 | 0.03323 / 0.01260 | 14.90% |
| **`UMi 5 dB 在线`** | `Independent_Adapt` | T1 / T2 | 0.03156 / 0.00958 | 0.01491 / 0.00322 | 0.00731 / 0.00148 | 0.00416 / 0.00089 | 0.02823 / 0.00940 | 14.27% |
| **`UMi 5 dB 在线`** | **`Refinement_Assisted`** | **T1 / T2** | **0.01992 / 0.00882** | **0.00851 / 0.00272** | **0.00391 / 0.00112** | **0.00235 / 0.00065** | **0.02159 / 0.00916** | **13.81%** |
| **`UMi 5 dB 在线`** | **`Joint_Adapt`** | **T1 / T2** | **0.01991 / 0.00881** | **0.00848 / 0.00272** | **0.00388 / 0.00112** | **0.00232 / 0.00065** | **0.02160 / 0.00916** | **13.81%** |
| **`UMa → TDL-C`** | `Frozen` | T1 / T2 | 0.06588 / 0.03086 | 0.03703 / 0.01092 | 0.02117 / 0.00429 | 0.01205 / 0.00195 | 0.02828 / 0.00743 | 5.79% |
| **`UMa → TDL-C`** | `Independent_Adapt` | T1 / T2 | 0.04218 / 0.01963 | 0.01789 / 0.00621 | 0.00751 / 0.00235 | 0.00335 / 0.00106 | 0.01340 / 0.00448 | 4.79% |
| **`UMa → TDL-C`** | `Refinement_Assisted` | T1 / T2 | 0.04223 / 0.01969 | 0.01791 / 0.00624 | 0.00752 / 0.00236 | 0.00337 / 0.00107 | 0.01339 / 0.00450 | 4.41% |
| **`UMa → TDL-C`** | **`Joint_Adapt`** | **T1 / T2** | 0.04223 / **0.01843** | 0.01791 / **0.00598** | 0.00753 / **0.00211** | 0.00336 / **0.00087** | **0.01339 / 0.00421** | **4.39%** |
| **`UMa → UMi`** | `Frozen` | T1 / T2 | 0.03262 / 0.01259 | 0.01881 / 0.00372 | 0.01013 / 0.00137 | 0.00578 / 0.00080 | 0.01488 / 0.00261 | 3.01% |
| **`UMa → UMi`** | `Independent_Adapt` | T1 / T2 | 0.01912 / 0.00837 | 0.00759 / 0.00237 | 0.00302 / 0.00086 | 0.00142 / 0.00042 | 0.00574 / 0.00172 | 2.68% |
| **`UMa → UMi`** | `Refinement_Assisted` | T1 / T2 | 0.01912 / 0.00839 | 0.00759 / 0.00238 | 0.00302 / 0.00086 | 0.00142 / 0.00043 | 0.00573 / 0.00173 | 2.56% |
| **`UMa → UMi`** | `Joint_Adapt` | T1 / T2 | **0.01911** / 0.00848 | **0.00759** / 0.00255 | **0.00302** / 0.00093 | **0.00142 / 0.00042** | **0.00573** / 0.00178 | **2.56%** |
| **`RT4 → RT2`** | `Frozen` | T1 / T2 | 0.00795 / 0.00468 | 0.00350 / 0.00135 | 0.00170 / 0.00054 | 0.00092 / 0.00026 | 0.00260 / 0.00095 | 3.48% |
| **`RT4 → RT2`** | `Independent_Adapt` | T1 / T2 | 0.00768 / 0.00468 | 0.00314 / 0.00149 | 0.00136 / 0.00060 | 0.00064 / 0.00027 | 0.00225 / 0.00101 | 3.47% |
| **`RT4 → RT2`** | `Refinement_Assisted` | T1 / T2 | **0.00745 / 0.00464** | 0.00303 / 0.00148 | 0.00133 / 0.00061 | 0.00064 / 0.00028 | 0.00221 / 0.00101 | **3.45%** |
| **`RT4 → RT2`** | **`Joint_Adapt`** | **T1 / T2** | 0.00748 / **0.00463** | **0.00302 / 0.00146** | **0.00132 / 0.00060** | **0.00063** / 0.00028 | **0.00220 / 0.00101** | **3.45%** |

![E2 核心机制：4 组受控双向闭环协同验证](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig2_e2_key_insight.png)

- **能够支持的研究论点**：
  1. **`T2 → 在线监督`**：在全部 4 个场景中，引入 T2 均稳定降低在线监督 SER（`TDL-C`: `4.79%→4.39%`；`UMi 5 dB`: `14.27%→13.81%`），并输出低方差精修信道 $\hat{H}_{T2}$。
  2. **`T2 精修监督 → T1 在线学习`**：在低 SNR 噪声流（`UMi 5 dB`）上，`Independent_Adapt` 在 batch 20 后发生明显向上漂移，甚至把冻结 T2 在 15/20 dB 从 `0.00137/0.00080` 拖累至 `0.00148/0.00089`；而 **`Refinement_Assisted / Joint_Adapt`** 将 `T1` 误差直接砍掉 **44%–47%**（15 dB `0.00731→0.00388`，20 dB `0.00416→0.00232`），跨种子标准差降低 5×，在 `RT4→RT2` 上亦全面优于 `Independent`。
  3. **`T1 在线适应 → 反哺后续 T2 精修`**：仅适配 `T1`（保持 `T2` 权重 100% 冻结），即让 `T2` 在 `UMi` 上 20 dB 误差骤降 **-47.5%**（`0.00080→0.00042`），在 `TDL-C` 上骤降 **-45.1%**（`0.00195→0.00107`），在 `UMi 5 dB` 上降 **-18.8%**（`0.00080→0.00065`）。
  4. **`Joint_Adapt` 完整闭环**：在强 OOD 漂移（`UMa→TDL-C`）下，去偏后的 `Joint_Adapt` 在 **5/10/15/20 dB 全信噪比段**及在线累计 AUC（`0.00450→0.00421`）上进一步击败 `Refinement_Assisted`（20 dB 再降 **-18.7%** 至 `0.00087`）；同时在 `RT4→RT2` 与 `UMi 5 dB` 上自动冻结 `T2` 避免过拟合与噪声破坏。
- **尚存局限（客观记录）**：
  - 在 **10–15 dB QPSK**（`UMa→UMi`、`UMa→TDL-C`）这类高 SNR 宽间距调制流上，因为 QPSK 判决裕度大且 3-Sigma 门控已滤除大部分离群符号，且 `T1` 在前 15 个 batch 内已迅速收敛，导致 `Refinement_Assisted` 相比 `Independent` 对最终 `T1` MSE 的增益微小（几乎持平）；`T2→T1` 监督反馈的决定性收益集中体现在低 SNR（5 dB）和早期/高阶调制场景。
  - 在 `UMa→UMi`（非极端 OOD）上，当 `T1` 通过精确 `[3,10]` 掩码已将冻结 `T2` 推至极低值（`0.00086/0.00043`）时，`Joint_Adapt` 微调 `T2` 仅在 20 dB 略优（`0.00042`），10–15 dB 仍有极轻微的 `~0.00007` 残余权衡。

---

## E3. Task-Aligned Learning：任务对齐验证（对应 Seed Paper Figure 8–9）

- **实验目的**：在**完全相同的 `UnifiedDDNetV2` 骨干、完全相同的预训练初始化（`t=0` 零差异）、完全相同的 T2 监督与更新预算**下，剥离并验证直接任务对齐学习、完整估计器联合更新以及掩码策略的实际贡献。
- **已有结果与新增实验**：全新实现 [paper_03_e3_task_aligned.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_03_e3_task_aligned.py)，在冻结共享编码器（`stem + snr_mlp + blocks[0..2]`）上离线充分预训练了独立的 2-block MAE 辅助解码头（验证 MSE 分别达 `0.00235` / `0.00703`），随后在 `RT4→RT2` 与 `UMa→UMi` 上进行 3-Seed 对比及掩码消融。
- **实验对照及结果**（3-Seed Mean ± Std，[e3_task_aligned_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e3_task_aligned/e3_task_aligned_results.csv)）：

| 场景 | 学习范式 / 掩码消融 | 更新范围 | T1 5 dB | T1 15 dB | T1 20 dB | T2 15 / 20 dB | 在线 AUC (T1) |
|---|---|---|---:|---:|---:|---:|---:|
| `RT4 → RT2` | `Frozen` | 无 | 0.00795 | 0.00170 | 0.00092 | 0.00054 / 0.00026 | — |
| `RT4 → RT2` | `Auxiliary_Learning` (MAE 辅助头) | 共享编码器 + 辅助头 | 0.01019 | 0.00225 ± 0.00014 | 0.00127 ± 0.00008 | 0.00067 / 0.00034 | 0.00337 |
| `RT4 → RT2` | `Direct_Learning` (直接重建) | **相同共享编码器** | **0.00752** | 0.00131 ± 0.00001 | 0.00064 ± 0.00000 | 0.00059 / 0.00027 | 0.00219 |
| `RT4 → RT2` | **`Unified_Learning`** (Random2+SNR) | 完整估计器 | **0.00752** | **0.00129 ± 0.00001** | **0.00062 ± 0.00000** | **0.00058 / 0.00026** | **0.00217** |
| `RT4 → RT2` | `Unified_FixedPilot` (无噪声注入) | 完整估计器 | 0.01065 | 0.00135 ± 0.00000 | 0.00063 ± 0.00001 | 0.00063 / 0.00028 | 0.00235 |
| `RT4 → RT2` | `Unified_Random2_NoSNR` (无噪声注入) | 完整估计器 | 0.00980 | 0.00129 ± 0.00001 | 0.00061 ± 0.00000 | 0.00058 / 0.00026 | 0.00226 |
| `UMa → UMi` | `Frozen` | 无 | 0.03262 | 0.01013 | 0.00578 | 0.00137 / 0.00080 | — |
| `UMa → UMi` | `Auxiliary_Learning` (MAE 辅助头) | 共享编码器 + 辅助头 | 0.03008 | 0.00825 ± 0.00011 | 0.00481 ± 0.00006 | 0.00150 / 0.00076 | 0.01248 |
| `UMa → UMi` | `Direct_Learning` (直接重建) | **相同共享编码器** | 0.01971 | 0.00355 ± 0.00002 | 0.00204 ± 0.00002 | 0.00097 / 0.00052 | 0.00613 |
| `UMa → UMi` | `Unified_Learning` (Random2+SNR) | 完整估计器 | **0.01959** | 0.00359 ± 0.00004 | 0.00211 ± 0.00004 | 0.00097 / 0.00052 | 0.00606 |
| `UMa → UMi` | **`Unified_FixedPilot`** (精确 `[3,10]`) | 完整估计器 | 0.02017 | **0.00301 ± 0.00000** | **0.00139 ± 0.00000** | **0.00086 / 0.00042** | **0.00579** |
| `UMa → UMi` | `Unified_Random2_NoSNR` | 完整估计器 | 0.02020 | 0.00352 ± 0.00003 | 0.00206 ± 0.00004 | 0.00098 / 0.00052 | 0.00608 |

![E3 任务对齐学习：Auxiliary vs Direct vs Unified 与掩码消融](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig3_e3_task_aligned.png)

- **能够支持的研究论点**：
  1. **辅助任务的梯度失配危害**：即便更换为强大的 2D Delay-Doppler 骨干，独立 MAE 辅助学习依然几乎无效（`UMi` 20 dB 仅 `0.00481`），甚至在 `RT2` 上**劣于冻结模型**（`0.00127` vs `0.00092`，负迁移！）。
  2. **直接任务对齐的决定性作用**：更新完全相同的共享编码器参数，仅将辅助损失替换为直接信道重建损失（`Direct_Learning`），即把误差大幅压低 **-49.6%（RT2）至 -57.6%（UMi）**。
  3. **精确导频掩码对齐 + SNR 噪声注入**：在 30 m/s 高多普勒下，将掩码精确对齐实际推理位置 `[3, 10]` 使 T1 20 dB 再降 **-34.1%**（`0.00211→0.00139`），而 0–12 dB 合成噪声注入防止了低 SNR（5 dB）遗忘（`0.01065→0.00752`），二者结合构成最终 `FastAutoGate v2` 的 `fixed_pilot_snr` 目标（`E2` 中兼得 `UMi 20dB = 0.00142` 与 `RT2 5dB = 0.00745`）。
- **尚存局限**：`Direct_Learning` 与 `Unified_Learning` 在 `Random2` 掩码下最终精度接近（因为 3 层共享编码器已涵盖 60% 主干容量），但 `Unified_Learning` 省去了分支拆分、在 `RT2` 与在线 AUC 上更优，且配合 `FixedPilot` 能充分释放输出头针对固定导频间距 $\Delta t=7$ 的多普勒插值能力。

---

## E4. Reliable Adaptation：闭环可靠性验证（对应 Seed Paper Figure 10–12）

- **实验目的**：(1) 验证 0 dB / 5 dB 低 SNR 噪声流下置信度门控与 3-Sigma 离群保护的必要性；(2) 在**固定推理计算量（`num_em_iters = 2` 及独立汇报 `1-iter`）**下，公平对比“始终冻结 T2 / 始终更新 T2 / 自动漂移门控 T2”三种模型更新策略。
- **已有结果与新增实验**：整合 `Exp 03/05/06/07`，通过 [paper_04_e4_e5_e8_e9.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_04_e4_e5_e8_e9.py) 使用统一 `FastAutoGate v2` 补齐了 0/5 dB 保护消融及固定 `num_em_iters=2` 的 T2 策略对照。
- **实验对照及结果**（[e4a_low_snr_reliability.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e4a_low_snr_reliability.csv)、[e4b_t2_policy_ablation.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e4b_t2_policy_ablation.csv)）：

**表 E4-A：0 dB / 5 dB 低 SNR 在线流可靠性保护消融（测试 15 / 20 dB MSE，固定 `em=2`）**

| 低 SNR 在线流 | 保护策略 | 更新次数 (T1 / T2 / 跳过) | T1 (15 / 20 dB) | T2 (15 / 20 dB) |
|---|---|---:|---:|---:|
| `RT2 0 dB` | `Frozen` | 0 / 0 / 0 | 0.00170 / 0.00092 | 0.00054 / 0.00026 |
| `RT2 0 dB` | `Ungated_NoProtect` | 85 / 85 / 0 | 0.01969 / 0.01120 (**12.2× 崩溃**) | 0.00596 / 0.00442 (**17.0× 崩溃**) |
| `RT2 0 dB` | **`Full_FastAutoGate`** | **0 / 0 / 125** | **0.00170 / 0.00092 (零退化)** | **0.00054 / 0.00026 (零退化)** |
| `UMi 0 dB` | `Frozen` | 0 / 0 / 0 | 0.01013 / 0.00578 | 0.00137 / 0.00080 |
| `UMi 0 dB` | `Ungated_NoProtect` | 85 / 85 / 0 | 0.01490 / 0.00945 (恶化 63%) | 0.00382 / 0.00217 (**2.7× 恶化**) |
| `UMi 0 dB` | **`Full_FastAutoGate`** | **0 / 0 / 125** | **0.01013 / 0.00578 (零退化)** | **0.00137 / 0.00080 (零退化)** |
| `UMi 5 dB` | `Frozen` | 0 / 0 / 0 | 0.01013 / 0.00578 | 0.00137 / 0.00080 |
| `UMi 5 dB` | `Ungated_NoProtect` | 85 / 85 / 0 | 0.00428 / 0.00270 | 0.00159 / 0.00103 (T2 退化!) |
| `UMi 5 dB` | **`Full_FastAutoGate`** | **85 / 0 / 0** | **0.00394 / 0.00241 (-58%)** | **0.00113 / 0.00066 (-18%)** |
| `RT2 5 dB` | `Frozen` vs `Ungated` vs **`Full`** | 0 / 85 / 85(T2=0) | `0.00092` vs `0.00272` vs `0.00139` | `0.00026` vs `0.00069` vs `0.00037` |

**表 E4-B：固定推理计算量（`num_em_iters = 2`）下三种 T2 更新策略对比**

| 场景 (`|Δρ_t|`) | `Always_Freeze_T2` (15 / 20 dB) | `Always_Update_T2` (15 / 20 dB) | **`AutoDrift_T2` (Ours, 15 / 20 dB)** | `AutoDrift` 决策 (`n2`) |
|---|---:|---:|---:|---|
| `RT4 → RT2` (`0.000`) | 0.00071 / 0.00030 | 0.00117 / 0.00039 (**退化 +30%**) | **0.00069 / 0.00029** | 自动冻结 (`n2=0`) |
| `UMa → UMi` (`0.061`) | **0.00087** / 0.00043 | 0.00094 / 0.00044 | 0.00093 / **0.00042** | 自动更新 (`n2=139`) |
| `UMa → TDL-C` (`0.063`) | 0.00236 / 0.00107 | 0.00210 / 0.00087 | **0.00210 / 0.00086 (-19.6%)** | 自动更新 (`n2=87`) |
| `UMi 5 dB` (`0.056`) | **0.00112 / 0.00066** | 0.00159 / 0.00103 (**退化 +56%**) | **0.00113 / 0.00066** | 置信保护 (`n2=0`) |

- **能够支持的研究论点**：双门控可靠性机制（`conf_gate=0.68` 保护 T1 避开 0 dB 崩溃、`t2_conf_gate=0.86` + `|Δρ_t|>0.035` 保护 T2 避开轻漂移与 5 dB 噪声）在固定推理计算量下兼具 `Always_Freeze` 的安全性与 `Always_Update` 在强 OOD（TDL-C）上的全部收益。
- **尚存局限**：在 `RT2 5 dB` 这类“预训练模型本身已很准（`0.00092`）但在线流 SNR 很低（5 dB）”的组合下，`conf_gate=0.68` 允许了 T1 更新导致轻微退化（`0.00092→0.00139`，但仍比 `Ungated` `0.00272` 稳健 2×）；根本解决需要在线引入漂移量与 SNR 联合门控决定 T1 学习率。

---

## E5. Efficiency：在线学习效率与完整系统资源核算

- **实验目的**：评估最终模型在不同在线数据量（32 至 10,000 TTIs）下的样本效率，并严格区分**批量摊销延迟 (`B=256`)** 与 **真实单帧延迟 (`B=1`)**，完整核算参数量、缓存及峰值显存。
- **已有结果与新增实验**：复用 `Exp 03/07` 设计，在 [paper_04_e4_e5_e8_e9.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_04_e4_e5_e8_e9.py) 中对最终 `FastAutoGate v2` 进行了全套数据效率与硬件开销实测（RTX A6000）。
- **实验对照及结果**（[e5_data_efficiency.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e5_data_efficiency.csv)、[e5_system_cost.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e5_system_cost.csv)）：

**表 E5-A：在线数据效率（`UMa → UMi`，15 / 20 dB MSE 与在线耗时）**

| 无标签在线 TTI 数 | `ChannelMAE_TTT` (15 / 20 dB, 耗时) | **`Ours_T1`** (15 / 20 dB) | **`Ours_T2`** (15 / 20 dB, 总耗时) |
|---:|---:|---:|---:|
| 32 (1 batch) | 0.01808 / 0.01733 (0.04 s) | 0.00964 / 0.00549 | **0.00133 / 0.00077** (0.1 s) |
| 128 (4 batches) | 0.01811 / 0.01702 (0.2 s) | 0.00728 / 0.00408 | **0.00122 / 0.00071** (0.5 s) |
| **512 (16 batches)** | 0.01471 / 0.01363 (0.3 s) | **0.00379 / 0.00197** | **0.00102 / 0.00054** (**2.7 s**) |
| 2,048 (64 batches) | 0.01305 / 0.01222 (1.2 s) | **0.00316 / 0.00156** | **0.00092 / 0.00043** (12.4 s) |
| 10,000 (312 batches) | 0.01086 / 0.00993 (10.2 s) | **0.00303 / 0.00142** | **0.00093 / 0.00042** (36.7 s; RT2 25.8 s) |

**表 E5-B：完整系统计算、显存与延迟核算（RTX A6000，PyTorch Eager 模式）**

| 方法 | 总参数量 | 在线可训练参数 | 回放缓存 | 在线峰值 VRAM | 批量摊销延迟 (`B=256`) | 真实单帧延迟 (`B=1`) |
|---|---:|---:|---:|---:|---:|---:|
| `LS_Bilinear` | 0 | 0 | 0 MB | 0 MB | 0.0011 ms/f | 0.928 ms |
| `ChannelMAE_TTT` | 185,468 | 105,216 | 0.25 MB | 423.7 MB | 0.1117 ms/f | 2.512 ms |
| **`Ours_T1 (UnifiedDDV2)`** | **279,722** | 279,722 (Adapter 版 84,602) | 7.88 MB | 645.0 MB | **0.1078 ms/f** | 7.976 ms |
| `Ours_T2 (1-Iter)` | 502,316 | 279,722 / 502,316 | 7.88 MB | 645.0 MB | 0.3318 ms/f | 14.004 ms |
| **`Ours_T2 (2-Iter)`** | **502,316** | 279,722 / 502,316 | 7.88 MB | 645.0 MB | 0.5198 ms/f | 22.760 ms |

![E4 可靠性保护、T2 策略消融与 E5 数据效率](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig4_e4_e5_reliability_efficiency.png)

- **能够支持的研究论点**：仅需 **512 个无标签 TTI（2.7 秒）**，`Ours_T1` 即在 `UMa→UMi` 20 dB 上超越目标域 `JointOracleLMMSE`（`0.00197` vs `0.00211`），`Ours_T2` 达 `0.00054`（比 `ChannelMAE-TTT` 跑完 10,000 TTI 还优 **18.4×**）；批量摊销吞吐下 `Ours_T1`（`0.1078 ms/f`）甚至快于 `ChannelMAE`（`0.1117 ms/f`），总峰值显存仅 `645 MB`。
- **尚存局限（坦诚汇报）**：在 PyTorch Eager 模式下，真实单帧（`B=1`）推理受 Python/CUDA kernel 启动开销与 2D FFT 调用次数影响，单帧耗时较高（`T1: 7.98 ms`，`T2 2-iter: 22.76 ms`），尚未满足 5G NR 1 ms TTI 实时单帧约束，实际基站部署需配合 TensorRT / CUDA Graph 融合优化或采用 1-iter 推理。

---

## E6. Offline Performance：源域离线估计性能（对应 Seed Paper Figure 13）

- **实验目的**：验证最终 T1 与 T2 估计器在原始训练分布（无域漂移）上的基础估计精度，避免出现“为在线适应牺牲离线性能”的隐患。
- **已有结果与新增实验**：与 E1 共用 [paper_01_e1_e6_motivation_offline.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_01_e1_e6_motivation_offline.py) 的实测输出（[e6_offline_performance.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e1_e6/e6_offline_performance.csv)）。
- **实验对照及结果**：

| 源域 | 方法 | 轨道 | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---:|---:|---:|---:|---:|
| `RT4` | `LS_Bilinear` | Track 1 | 0.83715 | 0.26508 | 0.08398 | 0.02663 | 0.00849 |
| `RT4` | `ALMMSE_SourceOracle` | Oracle | 0.02345 | 0.01159 | 0.00638 | 0.00355 | 0.00187 |
| `RT4` | `JointLMMSE_SourceOracle` | Oracle | 0.02222 | 0.01112 | 0.00573 | 0.00285 | 0.00134 |
| `RT4` | `ChannelMAE_Pretrained` | Track 1 | 0.06995 | 0.02247 | 0.00683 | 0.00455 | 0.00437 |
| `RT4` | **`Ours_T1_Pretrained`** | **Track 1** | **0.01153** | **0.00426** | **0.00170** | **0.00071** | **0.00033** |
| `RT4` | **`Ours_T2_Pretrained (2-Iter)`** | **Track 2** | **0.00977** | **0.00211** | **0.00058** | **0.00024** | **0.00011** |
| `UMa` | `LS_Bilinear` | Track 1 | 0.83733 | 0.26441 | 0.08351 | 0.02659 | 0.00849 |
| `UMa` | `ALMMSE_SourceOracle` | Oracle | 0.06047 | 0.02433 | 0.01096 | 0.00523 | 0.00241 |
| `UMa` | `JointLMMSE_SourceOracle` | Oracle | 0.05324 | 0.02258 | 0.01015 | 0.00461 | 0.00195 |
| `UMa` | `ChannelMAE_Pretrained` | Track 1 | 0.09520 | 0.02792 | 0.01022 | 0.00565 | 0.00379 |
| `UMa` | **`Ours_T1_Pretrained`** | **Track 1** | **0.03930** | **0.01475** | **0.00545** | **0.00219** | **0.00089** |
| `UMa` | **`Ours_T2_Pretrained (2-Iter)`** | **Track 2** | **0.02360** | **0.00583** | **0.00169** | **0.00060** | **0.00025** |

- **能够支持的研究论点**：我们的 2D Delay-Doppler + SNR FiLM 离线骨干本身极具竞争力——即便在源域离线状态下，`Ours_T1`（纯导频）已全段大幅超越源域 `JointLMMSE_SourceOracle`（RT4 20 dB `0.00033` vs `0.00134`，4.1×；UMa 20 dB `0.00089` vs `0.00195`，2.2×）与 `ChannelMAE`（`0.00437` / `0.00379`）；`Ours_T2` 更达 `0.00011 / 0.00025`。
- **尚存局限**：源域离线状态下，1-Iter `T2`（`0.00010 / 0.00023`）略优于 2-Iter（`0.00011 / 0.00025`），而目标域强漂移下 2-Iter 明显更优（E1 `UMi`: `0.00137` vs `0.00233`），固定 `num_em_iters = 2` 是面向动态目标域的合理统一折中。

---

## E7. Overall Performance：整体性能比较与 5G LDPC BER/BLER（对应 Seed Paper Figure 14）

- **实验目的**：对照 Seed Paper Figure 14 的全部核心基线，并在**全新未见独立 LDPC 编码测试集（`rt2_eval_indep.h5`、`umi_eval_indep.h5`）**上进行 **3-Seed 独立重复验证**，同时给出端到端 5G LDPC (658/1024) 编码 **BER / BLER** 通信性能评价。
- **已有结果与新增实验**：全新实现 [paper_05_e7_overall_and_ber.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_05_e7_overall_and_ber.py)，忠实移植官方 `third_party/ChannelMAE` 的 `HA03/Channelformer`（`transformers.py`）与 2-stage `DnCNN`（`DnCNN.py`），补充 `PseudoLabel_Online`、`Supervised_Online_Oracle`、经典 `SoftEM_Classical` 及 Sionna 5G LDPC 解码器 BER/BLER 评测。
- **实验对照及结果**（全新独立测试集 3-Seed Mean ± Std，[e7_overall_mse.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e7_overall/e7_overall_mse.csv)、[e7_ber_bler.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e7_overall/e7_ber_bler.csv)）：

**表 E7-A：全新独立测试集 3-Seed 复数 MSE 整体对比（RT4→RT2、UMa→UMi 及 OOD UMa→TDL-C）**

| 方法 | 轨道 | `RT4→RT2` 15 / 20 dB (Indep) | `UMa→UMi` 15 / 20 dB (Indep) | `UMa→TDL-C` 15 / 20 dB (OOD) |
|---|---|---:|---:|---:|
| `LS_Bilinear` | Track 1 | 0.02656 / 0.00844 | 0.03101 / 0.01289 | 0.03193 / 0.01383 |
| `HA03_Frozen` → `HA03_Online` | Track 1 | 0.01994 → 0.00997 / 0.00868 | 0.04251 → 0.04313 / 0.04055 | 0.06016 → 0.05349 / 0.05137 |
| `DnCNN_Frozen` → `DnCNN_Online` | Track 1 | 0.00305 → 0.00705 / 0.00304 | 0.01950 → 0.00975 / 0.00498 | 0.03577 → 0.01504 / 0.00885 |
| `ChannelMAE_Frozen` → **`ChannelMAE_TTT`** | Track 1 | 0.01903 → 0.01482 / 0.01368 | 0.01501 → 0.01009 / 0.00880 | 0.03662 → 0.02571 / 0.02277 |
| `PseudoLabel_Online` (朴素硬伪标签) | Track 1 | 0.00573 / 0.00190 | 0.00714 / 0.00265 | 0.01097 / 0.00440 |
| `ALMMSE_TargetOracle` | Oracle | 0.00206 / 0.00082 | 0.00581 / 0.00252 | 0.00687 / 0.00249 |
| `JointLMMSE_TargetOracle` | Oracle | 0.00187 / 0.00070 | 0.00469 / 0.00207 | 0.00572 / 0.00219 |
| `Supervised_Online_Oracle` (真实 `H` 标签!) | Oracle | 0.00112±0.00000 / 0.00053±0.00001 | 0.00286±0.00000 / 0.00131±0.00000 | 0.00738±0.00001 / 0.00325±0.00001 |
| `Ours_T1_Frozen` | Track 1 | 0.00167 / 0.00087 | 0.01011 / 0.00547 | 0.02117 / 0.01205 |
| **`Ours_T1_Online` (无标签纯导频)** | **Track 1** | **0.00127±0.00002 / 0.00060±0.00001** | **0.00296±0.00000 / 0.00138±0.00001** | **0.00752±0.00000 / 0.00336±0.00001** |
| `SoftEM_Classical` (需目标域 Oracle 协方差) | Track 2 | 0.00108 / 0.00022 *(5dB 崩溃 0.041)* | 0.00118 / 0.00042 *(5dB 崩溃 0.043)* | 0.00115 / 0.00035 *(5dB 崩溃 0.047)* |
| `Ours_T2_Frozen` | Track 2 | 0.00053 / 0.00024 | 0.00136 / 0.00073 | 0.00429 / 0.00195 |
| **`Ours_T2_Online` (无标签全帧, 固定 2-Iter)** | **Track 2** | **0.00058±0.00002 / 0.00025±0.00001** | **0.00092±0.00000 / 0.00041±0.00000** | **0.00210±0.00001 / 0.00087±0.00001** |

**表 E7-B：独立测试集端到端 5G LDPC (658/1024) 编码 BER / BLER 性能**

| 方法 | `RT4→RT2` 5 dB (BER / BLER) | `RT4→RT2` 15 dB (BER / BLER) | `RT4→RT2` 20 dB (BER / BLER) | `UMa→UMi` 5 dB (BER / BLER) | `UMa→UMi` 10 dB (BER / BLER) |
|---|---:|---:|---:|---:|---:|
| `LS_Bilinear` | 0.1547 / 0.930 | 0.0171 / 0.059 | 0.0072 / 0.027 | 0.1715 / 0.981 | 0.0093 / 0.065 |
| `HA03_Online` | 0.0561 / 0.236 | 0.0168 / 0.057 | 0.0134 / 0.036 | 0.0535 / 0.410 | 0.0054 / 0.032 |
| `DnCNN_Online` | 0.0561 / 0.231 | 0.0113 / 0.031 | 0.0048 / 0.015 | 0.0455 / 0.348 | 0.0005 / 0.004 |
| `ChannelMAE_TTT` | 0.0568 / 0.240 | 0.0150 / 0.047 | 0.0105 / 0.039 | 0.0415 / 0.318 | 0.0005 / 0.004 |
| `ALMMSE_TargetOracle` | 0.0531 / 0.229 | 0.0109 / 0.031 | 0.0046 / 0.014 | 0.0393 / 0.301 | 0.0012 / 0.010 |
| **`Ours_T1_Online`** | **0.0513 / 0.220** | **0.0109 / 0.030** | **0.0046 / 0.013** | **0.0340 / 0.280** | **0.0003 / 0.003** |
| **`Ours_T2_Online`** | **0.0513 / 0.219** | **0.0109 / 0.029** | **0.0046 / 0.013** | **0.0300 / 0.255** | **0.0003 / 0.003** |
| `Perfect_CSI` (理论下界) | 0.0496 / 0.211 | 0.0106 / 0.029 | 0.0045 / 0.012 | 0.0238 / 0.213 | 0.0000 / 0.000 |

![E6 源域离线性能、E7 独立测试集全基线对比与 5G LDPC BLER](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig5_e6_e7_overall_and_ber.png)

- **能够支持的研究论点**：
  1. **逼近有监督在线 Oracle**：在三个场景的全新独立测试集上，纯无标签 `Ours_T1_Online` 几乎与使用真实目标信道 `H` 训练的 `Supervised_Online_Oracle` 重合（`UMa→UMi`: `0.00296 / 0.00138` vs `0.00286 / 0.00131`，仅差 **3.5%–5.3%**；`TDL-C`: `0.00336` vs `0.00325`，仅差 **3.4%**！），大幅碾压 `HA03`、`DnCNN`、`ChannelMAE-TTT` 与朴素 `PseudoLabel_Online`。
  2. **突破 2-导频天花板且全 SNR 稳健**：`Ours_T2_Online` 在 `UMi` 达 `0.00041`（较 `ChannelMAE-TTT` 降 **95.3% / 21.5×**），且在 0–5 dB 下完全避免经典 `SoftEM_Classical` 的反馈发散（5 dB `0.00845` vs `0.04277`，**5.1×**）。
  3. **端到端通信收益显著**：信道估计精度的提升直接转化为 5G LDPC 编码增益——`RT2` 20 dB BLER 较 `ChannelMAE-TTT` 降 **3×**（`3.9% → 1.3%`，紧贴 `Perfect_CSI 1.2%`），`UMi` 5 dB BLER 降 **-6.3 个百分点**（`31.8% → 25.5%`，亦优于目标域 `ALMMSE_Oracle 30.1%`）。
- **尚存局限**：`RT4→RT2` 中 `Ours_T1` 与 `Ours_T2` 的 5G LDPC BLER 已双双触及 `Perfect_CSI` 物理下界（说明 QPSK 下 `0.0006` 与 `0.00025` MSE 在 BER 端差异饱和，但在 16/64-QAM 下该 MSE 差距将直接体现为显著 BER 增益）；此外在 `TDL-C` 20 dB 上，使用真实目标协方差的 `SoftEM_Classical`（`0.00035`）仍低于无协方差的 `Ours_T2_Online`（`0.00087`），但其在 0–5 dB 严重发散（`0.31 / 0.047`）。

---

## E8. Continual Adaptation：连续多城环境适应（对应 Seed Paper Figure 15）

- **实验目的**：在 `RT0 (City1) → RT3 (City4) → RT1 (City2) → RT4 (City5) → RT2 (City3)` 15 dB 连续多城切换流（16,000 TTIs）上，验证最终统一模型在持续非平稳环境下的因果在线跟踪能力。
- **已有结果与新增实验**：复用 `Exp 03` 的 `continual_rt_stream.h5` 与 `channelmae_rt0.pt`，在 [paper_04_e4_e5_e8_e9.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_04_e4_e5_e8_e9.py) 中离线预训练 `UnifiedDDNetV2` 与 `FullFrameNeuralEMNet`（`RT0`），使用最终 `FastAutoGate v2` 重新运行完整连续流。
- **实验对照及结果**（因果先推理后更新 MSE，[e8_continual_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e8_continual_summary.csv)）：

| 方法 | 阶段 1: RT3 | 阶段 2: RT1 | 阶段 3: RT4 | 阶段 4: RT2 | 全程累计 MSE | 相对 `ChannelMAE-TTT` |
|---|---:|---:|---:|---:|---:|---:|
| `Frozen_T1` (RT0 预训练) | 0.01520 | 0.08456 | 0.00497 | 0.03034 | 0.03373 | +7.9% |
| `ChannelMAE_TTT` | 0.02461 | 0.07085 | 0.00981 | 0.01986 | 0.03125 | 基准 |
| `Frozen_T2` (RT0 预训练) | 0.01178 | 0.07359 | 0.00389 | 0.02502 | 0.02854 | -8.7% |
| **`Ours_T1` (FastAutoGate v2)** | **0.00271** | **0.00367** | **0.00165** | **0.00158** | **0.00240** | **-92.3% (13.0×)** |
| **`Ours_T2` (FastAutoGate v2)** | **0.00185** | **0.00278** | **0.00106** | **0.00094** | **0.00166** | **-94.7% (18.8×)** |

- **能够支持的研究论点**：在剧烈突变城市（如 `RT1`，冻结误差暴涨至 `0.08456`、`ChannelMAE-TTT` 停留在 `0.07085`）下，我们的闭环在线适应机制在几十个 batch 内快速拉平误差，全过程累计 MSE 相比 `ChannelMAE-TTT` 降低 **92.3%（T1）至 94.7%（T2）**，相比自身冻结对照降低 **92.9%–94.2%**。
- **尚存局限**：连续切换时未显式重置优化器动量与回放缓冲区，城市切换瞬间会出现短暂的 5–15 batch 过渡尖峰（如图 E8 中 `RT3→RT1` 边界 `0.006` 迅速回落至 `0.0025`）。

---

## E9. Generalization：通信配置泛化（16-QAM、64-QAM 与 SIMO-4）

- **实验目的**：验证方法在更高阶调制（16-QAM、64-QAM，零重训复用 4-QAM 权重）与多天线接收（SIMO-4，`Nr=4` 双极化 ULA）下的泛化能力，并通过**冻结模型对照**明确剥离“基础骨干能力”与“在线适应净收益”。
- **已有结果与新增实验**：复用 `Exp 08/09` 的数据与 SIMO-4 权重，在 [paper_04_e4_e5_e8_e9.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_04_e4_e5_e8_e9.py) 中使用最终 `FastAutoGate v2`（固定 `em=2`）补齐 `Frozen_T1` / `Frozen_T2` 对照。
- **实验对照及结果**（[e9a_qam_with_frozen.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e9a_qam_with_frozen.csv)、[e9b_simo4_with_frozen.csv](file:///e:/0_antigravity_projects/paper_con1/runs/paper_e4_e5_e8_e9/e9b_simo4_with_frozen.csv)）：

**表 E9-A：16-QAM（20 dB）与 64-QAM（25 dB）冻结 vs 在线适应对照（零重训复用 4-QAM 权重）**

| 场景 & 调制 | `JointOracleLMMSE` | `ChannelMAE_Frozen` | `Ours_T1` (`Frozen → Online`) | `Ours_T2` (`Frozen → Online`) | 在线适应净增益 (T1 / T2) |
|---|---:|---:|---:|---:|---:|
| `RT4→RT2` 16-QAM (20 dB) | 0.00070 | 0.01658 | `0.00092` → **`0.00067`** | `0.00038` → `0.00053` | **-27.2%** / +39%* |
| `RT4→RT2` 64-QAM (25 dB) | 0.00026 | 0.01658 | `0.00061` → **`0.00029`** | `0.00026` → **`0.00024`** | **-52.5%** / **-7.7%** |
| **`UMa→UMi` 16-QAM (20 dB)** | 0.00220 | 0.01537 | `0.00563` → **`0.00130`** | `0.00121` → **`0.00059`** | **-76.9%** / **-51.2%** |
| **`UMa→UMi` 64-QAM (25 dB)** | 0.00100 | 0.01537 | `0.00333` → **`0.00064`** | `0.00115` → **`0.00038`** | **-80.8%** / **-67.0%** |

**表 E9-B：多天线 SIMO-4（`Nr=4` 双极化 ULA，`UMa 5 m/s → UMi 30 m/s`）冻结 vs 在线对照**

| 方法 (SIMO-4 `Nr=4`) | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB | 20 dB 相对冻结 / `ChannelMAE` |
|---|---:|---:|---:|---:|---:|---:|
| `SIMO4_ChannelMAE_TTT` (Exp 09) | 0.12162 | 0.05144 | 0.02710 | 0.02228 | 0.02137 | 基准 |
| `SIMO4_Oracle_JointLMMSE` (Exp 09) | 0.04891 | 0.02384 | 0.01042 | 0.00441 | 0.00177 | Oracle |
| `SIMO4_T1_Frozen` | 0.05931 | 0.03057 | 0.01774 | 0.01080 | 0.00651 | 冻结基准 |
| **`SIMO4_T1_Online`** | **0.05526** | **0.02099** | **0.00870** | **0.00377** | **0.00205** | **-68.5% / -90.4%** |
| `SIMO4_T2_Frozen` | 0.03217 | 0.00841 | 0.00337 | 0.00149 | 0.00074 | 冻结基准 |
| **`SIMO4_T2_Online` (MRC-EM)** | **0.03094** | **0.00791** | **0.00300** | **0.00128** | **0.00065** | **-12.2% / -97.0%** |

![E8 连续多城适应与 E9 高阶 QAM / SIMO-4 泛化](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig6_e8_e9_continual_generalization.png)

- **能够支持的研究论点**：剥离强预训练基础能力后，在线适应本身仍贡献了巨大的净收益——在 `UMa→UMi` 16/64-QAM 下在线学习将 `T1` 误差降低 **76.9%–80.8%**、将 `T2` 误差降低 **51.2%–67.0%**；在 SIMO-4 下在线学习将 `T1` 20 dB 误差降低 **68.5%**（`0.00651→0.00205`），并把 `T2` 推至全段大幅超越 4 天线 `Oracle_JointLMMSE`（`0.00065` vs `0.00177`）。
- **尚存局限**：`RT4→RT2` 16-QAM 20 dB 下，`Ours_T2_Online`（`0.00053`）反略逊于 `Ours_T2_Frozen`（`0.00038`），原因是 `t2` 仅在 4-QAM 离线预训练且在 `RT2` 冻结，未见过 16-QAM 非恒模置信度分布，且与适应后 `T1` 分布存在轻微偏移；联合 4/16/64-QAM 离线预训练即可消除此问题。

---

## 完整实验代码与原始产出索引

- **核心框架**：[fast_autogate.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/fast_autogate.py)、[round2_models.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/round2_models.py)、[qam_and_simo.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/qam_and_simo.py)
- **E1–E9 实验脚本**：[paper_01_e1_e6_motivation_offline.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_01_e1_e6_motivation_offline.py)、[paper_02_e2_key_insight.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_02_e2_key_insight.py)、[paper_03_e3_task_aligned.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_03_e3_task_aligned.py)、[paper_04_e4_e5_e8_e9.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_04_e4_e5_e8_e9.py)、[paper_05_e7_overall_and_ber.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_05_e7_overall_and_ber.py)、[paper_06_make_all_figures.py](file:///e:/0_antigravity_projects/paper_con1/experiments/paper_06_make_all_figures.py)
- **论文级图表**：[paper_fig1](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig1_e1_motivation.png)、[paper_fig2](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig2_e2_key_insight.png)、[paper_fig3](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig3_e3_task_aligned.png)、[paper_fig4](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig4_e4_e5_reliability_efficiency.png)、[paper_fig5](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig5_e6_e7_overall_and_ber.png)、[paper_fig6](file:///e:/0_antigravity_projects/paper_con1/reports/paper_figures/paper_fig6_e8_e9_continual_generalization.png)
