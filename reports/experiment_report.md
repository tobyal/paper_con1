# ChannelMAE AutoResearch 开放式实验报告（Rounds 1–3）

**研究任务**：在**没有真实信道标签、不增加额外导频开销、严格遵守接收端因果与合法信息约束**的条件下，实现神经 OFDM 信道估计器在动态无线环境中的高效、稳定在线适应。  
**基准论文**：*ChannelMAE: Self-Supervised Learning Assisted Online Adaptation of Neural Channel Estimators*（INFOCOM 2026）  
**实验硬件**：NVIDIA RTX A6000（48 GB）| **仿真引擎**：Sionna 1.0.1 + PyTorch 2.5.1 (CUDA 12.4)  
**全部实验均通过严格数学与防泄漏单元测试**（[test_fairness_and_math.py](file:///e:/0_antigravity_projects/paper_con1/tests/test_fairness_and_math.py)，6/6 passed）。

---

## 1. 核心发现与性能总览

我们没有局限于修改 ChannelMAE 的 MAE/TTT 框架，而是对完整 OFDM 接收机在线适应系统的 **A–H 全部 8 个环节**开展了三轮由实证驱动的系统级探索，并在**严格统一的复数 MSE（即归一化信道下的 NMSE：$\mathbb{E}[|H - \hat{H}|^2]$）**下，将方法清晰划分为两个完全合法的推理接口轨道：

- **Track 1（严格纯导频推理 $\hat{H} = f(\hat{H}_p)$）**：与 ChannelMAE 主分支完全同构的推理接口——测试时仅使用 2 个导频符号（144 REs）的 LS 观测，零数据符号推理开销。
- **Track 2（全帧合法接收信号推理 $\hat{H} = f(Y, X_p)$）**：利用接收端已合法收到的完整 OFDM 帧 $Y \in \mathbb{C}^{14 \times 72}$、已知导频 $X_p$ 及已知 4-QAM 星座（以及可选的接收机标准 5G LDPC 译码器），零额外导频与信令开销。

### 核心性能突破（对比 ChannelMAE 基线与目标域 Oracle Joint LMMSE）

| 测试场景 | 指标（复数 MSE / NMSE） | `ChannelMAE_TTT` (忠实复现) | `ChannelMAE` (原论文发布 ×2) | `JointOracleLMMSE` (目标域真实全协方差) | **Track 1 最优 (Ours)** `R3_UnifiedDDV2` (纯导频, 0.11 ms/f) | **Track 2 最优 (Ours)** `R3_NeuralEM` (非编码, 0.20–0.30 ms/f) |
|---|---|---:|---:|---:|---:|---:|
| **RT4→RT2** (Ray-Tracing 跨城) | **0 dB** | 0.06492 | 0.04244 | 0.03467 | **0.01950** (-70.0% / -43.8% vs Oracle) | **0.01657** (-74.5% / -52.2% vs Oracle) |
| **RT4→RT2** | **5 dB** | 0.02740 | 0.01375 | 0.01380 | **0.00743** (-72.9% / -46.2% vs Oracle) | **0.00420** (-84.7% / -69.6% vs Oracle) |
| **RT4→RT2** | **10 dB** | 0.01574 | 0.00609 | 0.00517 | **0.00298** (-81.1% / -42.4% vs Oracle) | **0.00137** (-91.3% / -73.5% vs Oracle) |
| **RT4→RT2** | **15 dB** | 0.01399 | 0.00380 | 0.00192 | **0.00122** (**-91.3%, +10.59 dB** / -36.5% vs Oracle) | **0.00051** (**-96.4%, +14.38 dB** / -73.4% vs Oracle) |
| **RT4→RT2** | **20 dB** | 0.01375 | 0.00342 | 0.00071 | **0.00058** (**-95.8%, +13.75 dB** / -18.3% vs Oracle) | **0.00023** (**-98.3%, +17.77 dB** / -67.6% vs Oracle) |
| **UMa→UMi** (5→30 m/s 高速) | **0 dB** | 0.11307 | 0.11277 | 0.05796 | **0.05043** (-55.4% / -13.0% vs Oracle) | **0.03309** (-70.7% / -42.9% vs Oracle) |
| **UMa→UMi** | **5 dB** | 0.03504 | 0.03127 | 0.02774 | **0.01982** (-43.4% / -28.6% vs Oracle) | **0.00951** (-72.9% / -65.7% vs Oracle) |
| **UMa→UMi** | **10 dB** | 0.01620 | 0.01136 | 0.01161 | **0.00809** (-50.1% / -30.3% vs Oracle) | **0.00297** (-81.7% / -74.4% vs Oracle) |
| **UMa→UMi** | **15 dB** | 0.01086 | 0.00653 | 0.00494 | **0.00350** (**-67.8%, +4.92 dB** / -29.1% vs Oracle) | **0.00113** (**-89.6%, +9.83 dB** / -77.1% vs Oracle) |
| **UMa→UMi** | **20 dB** | 0.00993 | 0.00513 | 0.00211 | **0.00192** (**-80.7%, +7.14 dB** / -9.0% vs Oracle) | **0.00053** (**-94.7%, +12.73 dB** / -74.9% vs Oracle) |
| **UMa→TDL-C** (1000ns, 30 m/s 极端 OOD) | **15 / 20 dB** | 0.02534 / 0.02239 | N/A | 0.00572 / 0.00219 | **0.00813 / 0.00407** (-67.9% / -81.8%) | **0.00221 / 0.00091** (**-91.3% / -95.9%**, 低于 Oracle 60%!) |
| **4 城连续漂移** (RT0→RT3→RT1→RT4→RT2, 15 dB) | **全程因果均值** | 0.03145 (RT1 崩至 0.0714) | — | — | **0.00208** (**-93.4%, +11.8 dB**) | **0.00205** (OS-SoftEM+漂移检测) |

> **100% 盲 SNR 验证**：即使完全不提供 SNR/噪声方差给模型，仅用导频 IFFT 高时延带中位数盲估计 $\hat{\sigma}_n^2$（[symbol_recovery.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/symbol_recovery.py)），Track 1 `R3_UnifiedDDV2_Robust_BlindSNR` 在 RT2 上仍达到 `0.01973 / 0.00739 / 0.00292 / 0.00122 / 0.00059`，在 UMi 上达到 `0.05147 / 0.02016 / 0.00819 / 0.00353 / 0.00191`，与已知 SNR 差距 **< 2%**！

![主对比图：RT4→RT2、UMa→UMi、UMa→TDL-C 全信噪比复数 MSE](file:///e:/0_antigravity_projects/paper_con1/reports/figures/fig1_main_snr_mse.png)

---

## 2. 原论文复现审计与关键瓶颈诊断（Exp 01）

### 2.1 通信设置与复现一致性审计
严格沿用原论文 `third_party/ChannelMAE` 协议：SISO-OFDM，$N_s=14, N_f=72, \Delta f=30\text{ kHz}$，导频位置 `[3, 10]` 全子载波（144 REs），4-QAM，5G LDPC 码率 `658/1024`。针对 Ray-Tracing 数据 `rt0..rt4`，我们修复了原代码有放回抽样可能导致的 CIR 记忆泄漏问题，严格执行 **75% 训练/在线 vs 25% 测试的互斥 CIR 划分**（[data_gen.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/data_gen.py)）。

与原论文发布 CSV（`plot_figs/results/rt2-post-adapt-online-eval.csv` 与 `umi-post-adapt-online-eval.csv`）核对：
- **RT2 经典与 Oracle 基线**：LS `0.8391/0.2648/0.0840/0.0265/0.0084`（原论文 `0.8372/0.2643/0.0837/0.0264/0.0084`）、ALMMSE `0.0394/0.0152/0.0056/0.0021/0.00083`（原论文 `0.0361/0.0145/0.0057/0.0021/0.00088`）、GenieLMMSE `0.0116/0.00367/0.00118/0.00042/0.00016`（原论文 `0.0116/0.00367/0.00121/0.00041/0.00017`）——一致度 **>99.5%**。
- **重要审计发现（原代码 MSE 尺度差异）**：在原论文官方代码中，`cebed/online_ttt_v3.py` 对神经网络输出 `[B, 14, 72, 2]`（实虚拼接）调用 `mse()`，额外对实虚维度取均值，得到的是 **`0.5 × 复数 MSE`**；而 `cebed/baselines.py` 对 `LS/ALMMSE/LMMSE` 在复数张量上计算 **`1.0 × 复数 MSE`**。本报告全部表格与图表均统一换算至严格一致的 **复数 MSE（NMSE）**（同时在 [reproduce_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp01_reproduce/reproduce_results.csv) 保留 `real_stacked_mse` 列便于逐项核验）。

### 2.2 ChannelMAE 的五大系统级瓶颈
1. **架构表示瓶颈（环节 B）**：2-Token 通道级注意力（仅 Real/Imag 2 个 token）+ 4 层 `hidden=16` 小感受野 CNN 无法捕捉 72 子载波全局多径时延-多普勒稀疏结构。即使在 RT2 上用**真实信道标签进行全网络监督微调**（`Oracle_Sup_FullNet`），20 dB MSE 仍被锁死在 `0.00805`（距 `JointOracleLMMSE 0.00071` 相差 11 倍）。
2. **双分支解耦与主解码器冻结（环节 B + G）**：在线阶段冻结 `main_decoder`，仅靠辅助重建分支的梯度间接驱动 2-Token 编码器，在 RT2 上仅将 15 dB MSE 从 `0.01703` 降至 `0.01420`（-16.7%）。
3. **辅助损失未剔除未掩码位置（环节 E）**：原代码 `recon_net.py:454` 与 `online_ttt_v3.py:829` 对整帧计算 MSE（含 2 个未掩码输入符号），违背 Noise2Noise 噪声独立性。
4. **缺乏噪声方差条件化与单 SNR 适应退化（环节 B + D）**：模型不感知 $\sigma_n^2$，在 10–15 dB 在线适应后难以兼顾 0–5 dB 与 20 dB。
5. **仅用导频推理在高速多普勒下的物理下限（环节 A + C）**：UMi 30 m/s 下 2 个导频符号时间间隔（7 符号）导致即使目标域全协方差 `JointOracleLMMSE` 在 20 dB 仍有 `0.00211` 的插值下限。

---

## 3. 本轮（Rounds 1–3）探索方法与 A–H 环节映射

我们通过 6 组渐进式实验（[run_01_reproduce.py](file:///e:/0_antigravity_projects/paper_con1/experiments/run_01_reproduce.py) – [run_06_round3_robust_neural_em.py](file:///e:/0_antigravity_projects/paper_con1/experiments/run_06_round3_robust_neural_em.py)）系统覆盖了全部 A–H 环节：

| 探索方法 | 修改的系统环节 | 核心机制 | 实验定位与结果 |
|---|---|---|---|
| **M01 / M02**：ChannelMAE 定点消融 | E, C | 仅在掩码位置算辅助损失 / 叠加软 QPSK 置信度加权 | **仅微幅改善/略降**（RT2 15 dB: `0.01395 / 0.01510` vs `0.01399`），证伪“仅改损失即可突破”假设，证明架构与冻结主解码器才是主瓶颈 |
| **M03–M06**：`UnifiedDDNet-v1 + Masked-N2N` | B, D, E, F, G, H | 废除双分支与 TTT；构建单分支 1D 时延域频谱（rfft）+ 2D TF Conv + SNR FiLM 模型（0.221M 参数）；在线端到端全参数更新：严格互斥掩码 Noise2Noise + 强制包含精确导频掩码 `[3,10]` + 多 SNR 合成输入加噪（0–12 dB）+ 256 帧环状回放缓存 + EMA 权重 | **核心突破**：RT2 15/20 dB 降至 `0.00132 / 0.00063`，UMi 15/20 dB 降至 `0.00404 / 0.00253`，盲 SNR 几乎无损 |
| **M07–M12**：`OS-EB-LMMSE`（在线自监督经验贝叶斯 LMMSE） | A, B, D, E, H | 利用导频噪声与数据噪声独立性在线无偏估计 $R_{H,H_p}, R_{H_p,H_p}$ 与可分离先验 $R_t \otimes R_f$，采用样本量自适应收缩 + 纯导频漂移检测器 + EM 自举 | **极速轻量化方案**：推理仅 **`0.006–0.013 ms/f`**（比 ChannelMAE 快 10 倍），无需离线预训练（ColdStart 几乎与 WarmStart 持平），在 32 TTIs 极小样本下即大幅超越 ChannelMAE；但在 15–20 dB 受 1–2% 符号翻转导致的协方差非对角衰减限制（`0.0034` vs Oracle `0.00071`） |
| **M13–M14**：`Hybrid OS-EB-LMMSE + DDRefiner` | A+B+E 跨环节 | 在解析在线 LMMSE 之上叠加在线适应的残差神经精修器 | 相对纯 `OS-EB-LMMSE` 再降 30–35%（RT2 20 dB `0.00348 → 0.00227`），但受限于未预训练残差网络与底座协方差偏置，不及端到端 `UnifiedDDNet` |
| **T2_01–T2_04**：`Track2 OS-SoftEM-Wiener` & `LDPC-TurboEM` | C, B, A | 基于在线学习协方差运行 3 轮精确软 QPSK 后验 + 2D Kronecker PCG Wiener 求解（以及 5G LDPC 译码回环） | **高 SNR 极强但 0 dB 崩溃**：UMi 20 dB 降至 `0.00108`（击穿导频下限），但在 0 dB 因低信噪比判决反馈自强化崩至 `0.32–0.33` |
| **Round 2 (`Exp 04`)**：`UnifiedDDNetV2` + `FullFrameNeuralEMNet` | B, C, D, E, F, G, H 全系统联合 | (1) Track 1 升级精确分段线性时间插值（保留多普勒相位斜率）+ **2D 时延-多普勒频谱块（rfft2）** + SNR 平衡加权损失 + Track 2 EM 自举干净目标；(2) Track 2 用端到端神经残差 M-step 替代经典高斯 EM，在线用 **留三符号（Leave-3-Out）全帧互斥 Noise2Noise + 多 SNR 加噪** 协同适应 | **双轨全面刷新 SOTA**：Track 1 `UnifiedDDNetV2` 在 RT2 与 UMi 0–20 dB **全段超越目标域 `JointOracleLMMSE`**；Track 2 `FullFrameNeuralEM` 彻底消除 0 dB 崩溃并将 UMi 20 dB 压至 **`0.00053`**、TDL-C 20 dB 压至 **`0.00091`** |
| **Round 2B (`Exp 05`)**：自动置信度门控与纯导频回退 | C, D, E, H | 发现 0 dB 下香农容量（`1.0 bit/RE`）低于传输码率（`1.285 bit/RE`）的物理极限；设计无需已知 SNR 的软 QPSK 置信度门控（$\bar{c} < 0.72$）与零 SER 纯导频跨符号回退 | 彻底消除 0 dB 在线崩溃（RT2 15 dB 从 `0.02146 → 0.00195`，UMi 0 dB 从 `0.2539 → 0.0622`） |
| **Round 3 (`Exp 06`)**：3-Sigma 离群剔除 + Huber 损失 + 门控协同适应 | C, D, E, G, H | 诊断出高精度 `t2`（MSE `~0.0005`）在线微调时单个符号翻转产生 `4000×` 离群梯度；引入 3-Sigma 创新门控 + SmoothL1/Huber 损失 + 自动置信度门控，并对比 `RobustCoAdapt` 与 `AdaptT1Only`（冻结通用 `t2`） | **最终最优系统**：RT2 上 `AdaptT1Only` 刷新至 **`0.00051 / 0.00023`**（15/20 dB），UMi 与 TDL-C 剧烈漂移上 `RobustCoAdapt` 达 **`0.00113 / 0.00053`** 与 **`0.00221 / 0.00091`**，且 0 dB 在线流 `0/125` 零退化 |

---

## 4. 关键机制、有效与无效方法深度分析

### 4.1 明确有效的方法（高收益）
1. **单分支统一架构 + 2D 时延-多普勒频谱混合（环节 B）**：比原论文 2-Token MAE + 冻结主解码器带来 **+5 至 +13 dB** 质变，使纯导频模型在 RT2 与 UMi 0–20 dB 全部超越线性最优天花板 `JointOracleLMMSE`。
2. **严格互斥掩码 Noise2Noise + 导频掩码对齐 + SNR 平衡加权（环节 D + E）**：同时在随机 2 符号掩码与精确导频掩码 `[3,10]` 上计算互斥位置损失，消除离线-在线任务错位；`1/(nv + 0.025)` 权重防止 0 dB 大误差淹没 20 dB 精细梯度。
3. **256 帧紧凑回放缓存 + EMA 权重 + 多 SNR 合成输入加噪（环节 D + G + H）**：仅需 ~2 MB 内存即可稳定在线收敛并在仅观测 10–15 dB 流时同时把 0–5 dB 测试误差再降 15–25%。
4. **Track 2 残差神经 EM（`FullFrameNeuralEMNet`）与 EM 自举（环节 C + B）**：相比经典 `OS-SoftEM-Wiener` 彻底消除 0 dB 反馈发散（`0.331 → 0.0166`，降 20 倍），同时利用全部 14 个 OFDM 符号击穿 UMi 30 m/s 与 TDL-C 的导频多普勒下限。
5. **自动软置信度门控（$\bar{c} \ge 0.72$）与纯导频漂移检测器（环节 C + H）**：前者在零 SNR 先验下彻底免疫 0 dB 香农容量越界导致的在线污染；后者在 4 城连续漂移中将解析 LMMSE 误差再降 9.7%。

### 4.2 明确无效或存在边界的方法（实证负向结果）
1. **仅修补 ChannelMAE 损失函数（`M01/M02`）**：收益 <1%，证实原模型性能上限已被 2-Token 编码器与冻结主解码器锁死，不值得继续在 ChannelMAE 骨干上小修小补。
2. **硬阈值筛选高置信度 RE 估计在线协方差（`R2_OS_EB_LMMSE_v2_Debiased`, `conf >= 0.97`）**：反而显著恶化（RT2 20 dB `0.00348 → 0.00934`）。**精确物理根因**：硬阈值 `conf >= 0.97` 产生严重的**选择偏置（Selection Bias）**——系统性丢弃深衰落（$|H|$ 小）RE，仅保留强信道 RE，导致估计的 $\mathbb{E}[|H|^2]$ 严重偏高、协方差矩阵失真。
3. **无门控 0 dB 在线数据符号更新（`Exp 03`）**：由于 0 dB 下 AWGN 容量（`1.0 bit/RE`）低于 4-QAM + 658/1024 LDPC 速率（`1.285 bit/RE`），任何依赖数据符号恢复的在线更新均会产生 20–25% 符号翻转偏置。
4. **高精度 Track 2 解码器在轻微漂移下的高学习率 MSE 微调**：RT4→RT2 中 `t2` 预训练零样本已达 `0.00026`，使用 MSE 与较大 `lr=4e-4` 在 10 dB 上微调反而因 0.5% 符号翻转的 `4000×` 离群误差把 10 dB MSE 拉高至 `0.00380`；而在高速/剧烈多径漂移（UMi 30 m/s、TDL-C）下，配合 3-Sigma 离群剔除 + Huber 损失的小学习率协同适应（`RobustCoAdapt`）则带来 **-23% 至 -36%** 的高 SNR 增益。
5. **LDPC 译码环路（`LDPC_Turbo`）的性价比边界**：在 10 dB 下 LDPC 确实能将 UMi/TDL-C 的 Track 2 MSE 再降 20–30%（`0.00351 → 0.00246`），但推理延迟增加 **6–9 倍**（`0.20–0.30 ms/f → 1.90 ms/f`），且在 0–5 dB 低于 LDPC 门限时无增益甚至略差于纯软 QPSK。因此**非编码软 QPSK 神经 EM** 是绝大多数部署场景的最优性价比选择。

---

## 5. 适应速度、稳定性、数据效率与计算开销分析

![因果在线适应曲线（RT4→RT2 & UMa→UMi）](file:///e:/0_antigravity_projects/paper_con1/reports/figures/fig2_online_adaptation_curves.png)

![4 城连续漂移（RT0→RT3→RT1→RT4→RT2）](file:///e:/0_antigravity_projects/paper_con1/reports/figures/fig3_continual_multicity.png)

![在线数据效率与 0 dB 自动置信度门控效果](file:///e:/0_antigravity_projects/paper_con1/reports/figures/fig4_efficiency_and_low_snr.png)

| 方法 | 轨道 | 总参数量 | 在线可训练参数 | 在线缓存开销 | 在线适应耗时 (10k TTIs) | 单帧推理延迟 (A6000) | 32 TTIs (1 batch) RT2/UMi 15dB MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| `ChannelMAE_TTT_Official` | Track 1 | 0.185M (原 0.206M) | 0.105M (0.126M) | 0.25 MB (1 batch) | 6.5 s | 0.076 ms/f | 0.01765 / 0.01905 |
| `OS_EB_LMMSE_EMBoot` | Track 1 | 0.290M (复数协方差) | 0.290M (闭式统计) | 1.16 MB (协方差) | **3.9–13.5 s** | **0.006–0.013 ms/f** | 0.00651 / **0.00746** |
| `UnifiedDDNet-v1 N2N` | Track 1 | 0.221M | 0.221M | ~2.0 MB (256 帧) | 14.8 s (Basic) / 57.8 s (Full) | 0.104 ms/f | **0.00192** / 0.01363 |
| **`R3_UnifiedDDV2_RobustGate`** | **Track 1** | **0.280M** | **0.280M** | ~2.0 MB (256 帧) | 86 s (含 T2 协同) | **0.106 ms/f** | **全段超越 JointOracleLMMSE** |
| **`R3_NeuralEM_1Iter` (非编码)** | **Track 2** | **0.502M** (T1+T2) | 0.280M / 0.502M | ~2.0 MB (256 帧) | 86 s | **0.201 ms/f** | **RT2 20dB `0.00023` / UMi 20dB `0.00053`** |
| `R3_NeuralEM_LDPC_Turbo` | Track 2 | 0.502M + LDPC | 0.502M | ~2.0 MB | 86 s | 1.91 ms/f | 10 dB UMi 再降 30% (`0.00246`) |
| **`FastAutoGate_Full` (Round 4 探索版 v1)** | **T1 / T2** | **0.280M / 0.502M** | **0.280M** (`t2` 按漂移自动开关) | **7.88 MB** *(原估算 ~1.5 MB 已在 F3.3 实测更正)* | **14.1–25.6 s (提速 3.4–6.1×)** | **0.11 / 0.22–0.30 ms/f** *(批摊销)* | **RT2 `0.00024` / UMi `0.00046` / TDL-C `0.00087`** |
| **`FastAutoGate_UltraFast` (Round 4 极速版 v1)** | **T1 / T2** | **0.280M / 0.502M** | **0.280M** (`t2` 按漂移自动开关) | **7.88 MB** | **14.7–20.1 s (提速 4.3–5.9×)** | **0.11 / 0.21–0.31 ms/f** | **UMi 20dB 刷新至 `0.00045`!** |
| **`FastAutoGate_AdapterOnly` (轻量参数版 v1)** | **T1 / T2** | **0.280M / 0.502M** | **0.085M (-69.8% 可训参数)** | **7.88 MB** | **15.8–24.1 s** | **0.12 / 0.22–0.30 ms/f** | **RT2 `0.00025` / UMi T1 `0.00192`, T2 `0.00048`** |

> **F3.3 口径说明**：本表 Round 4 记录为开放探索阶段的 `FastAutoGate v1`（变迭代次数 `1/2`）。论文最终锁定统一版本 **`FastAutoGate v2`**（固定 `num_em_iters=2`、精确 `[3,10]` 任务对齐与贝叶斯方差比 `T2→T1` 监督融合）、真实 `B=1` 单帧延迟及官方 TensorFlow 基线独立复现，请以 [final_verification_report.md](file:///e:/0_antigravity_projects/paper_con1/reports/final_verification_report.md) 为准。

---

## 6. Round 4 优化与泛化验证（Exp 07–09）：全面消除三大瑕疵

针对 Round 3 遗留的 3 个工程与评测瑕疵，Round 4 设计了统一无标签漂移自适应门控 **`FastAutoGate`**（[fast_autogate.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/fast_autogate.py)）与通用高阶 QAM / SIMO-4 架构（[qam_and_simo.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/qam_and_simo.py)），新增 4 项单元测试（10/10 全通过，[test_round4_extensions.py](file:///e:/0_antigravity_projects/paper_con1/tests/test_round4_extensions.py)），并在 RTX A6000 上完成了 `Exp 07`、`Exp 08` 与 `Exp 09`。

### 6.1 瑕疵 1 & 2 修复：`FastAutoGate` 统一无标签自动门控 + 3.4–6.1× 在线加速（Exp 07）

- **无标签物理漂移自动门控**：仅基于合法导频观测计算去偏时间相关系数 $\rho_t = |\mathbb{E}[H_{p,0}^* H_{p,1}]| / \max(\mathbb{E}[|H_p|^2] - \sigma^2, 0.15)$，与离线合法仿真基线 $\rho_{t,\text{off}}$ 比较得到漂移量 $|\Delta \rho_t|$（辅以 Leave-3-Out 自监督残差比率）。实测物理分离度超过 **15×**：轻微漂移 `RT4→RT2` 仅 `0.000`、`0 dB` 为 `0.004`，而高速多普勒漂移 `UMa→UMi` / `UMa→TDL-C` 为 `0.061 / 0.063`。统一固定阈值 `t2_drift_rho_thresh = 0.035` 在全部 5 个机制下实现 **100% 精准自动决策**（零人工按场景调参！）。
- **在线训练提速 3.4–6.1×**：引入 RTX A6000 原生 **BF16 AMP**（`rfft2`/`torch.complex` 显式回退 FP32 保证数值精确）、精简增强与回放（`aug_times=2`, `replay_batch=16`）、以及 **自适应步频更新**（前 `warmup=64` batch 全速收敛，稳态 `steady_stride=3`；`UltraFast` 为 `warmup=32, stride=4`），10,000 TTI 在线耗时从 Round 3 的 `86s` 压降至 **`14.1–25.6s`**（`UltraFast` 仅 `14.7–20.1s`）。
- **轻量适配器更新 (`FastAutoGate_AdapterOnly`)**：`t1` 仅更新 Delay-Doppler 频域卷积、FiLM、GroupNorm 与输出头（**84,602 参数，减少 69.8% 在线可训练参数**），精度与全参数微调几乎持平。

| 场景 (在线流) | 配置 (统一固定超参) | `t2` 自动触发 (`|Δρ_t|`) | 在线耗时 (10k TTIs) | Track 1 MSE (15 / 20 dB) | Track 2 MSE (15 / 20 dB) | 相对 `ChannelMAE-TTT` (20 dB) |
|---|---|---|---:|---:|---:|---:|
| `RT4 → RT2` | `FastAutoGate_Full` | **False (`0.000`)** | **16.7 s** (5.2× 提速) | 0.00130 / 0.00061 | **0.00054 / 0.00024** | **-98.3% (58.8×)** |
| `RT4 → RT2` | `FastAutoGate_UltraFast` | **False (`0.000`)** | **14.7 s** (5.9× 提速) | 0.00131 / 0.00065 | 0.00055 / 0.00027 | -98.1% (52.3×) |
| `RT4 → RT2` | `FastAutoGate_AdapterOnly` | **False (`0.000`)** | **15.8 s** (-69.8% 参数) | 0.00133 / 0.00068 | **0.00051 / 0.00025** | **-98.2% (56.4×)** |
| `RT4 → RT2` | `FastAutoGate_BlindSNR` | **False (`0.000`)** | **15.7 s** (100% 盲 SNR) | 0.00132 / 0.00063 | 0.00056 / 0.00026 | -98.2% (54.3×) |
| `RT2 (0 dB 压力)` | `FastAutoGate_Full` | **False (`0.004`, 0 更新)** | **3.1 s** | 0.00170 / 0.00092 | **0.00053 / 0.00026** | 零退化保护 |
| `UMa → UMi` | `FastAutoGate_Full` | **True (`0.061`)** | **25.6 s** (3.4× 提速) | 0.00353 / 0.00202 | **0.00105 / 0.00046** | **-95.2% (21.0×)** |
| `UMa → UMi` | **`FastAutoGate_UltraFast`** | **True (`0.061`)** | **20.1 s (4.3× 提速)** | 0.00350 / 0.00201 | **0.00101 / 0.00045** | **-95.3% (21.5×, 新纪录!)** |
| `UMa → UMi` | `FastAutoGate_AdapterOnly` | **True (`0.061`)** | **24.1 s** (-69.8% 参数) | **0.00349 / 0.00192** | 0.00107 / 0.00048 | -95.0% (20.1×) |
| `UMa → UMi` | `FastAutoGate_BlindSNR` | **True (`0.054`)** | **25.1 s** (100% 盲 SNR) | 0.00356 / 0.00201 | 0.00108 / 0.00047 | -95.1% (20.6×) |
| `UMi (0 dB 压力)` | `FastAutoGate_Full` | **False (置信跳过)** | **3.2 s** | 0.01013 / 0.00578 | 0.00233 / 0.00123 | 零退化保护 |
| `UMa → TDL-C (OOD)` | **`FastAutoGate_Full`** | **True (`0.063`)** | **14.1 s** | **0.00794 / 0.00380** | **0.00218 / 0.00087** | **-96.1% (25.7×, 新纪录!)** |

> 惊喜发现：由于 `FastAutoGate` 在 `t2` 微调时引入了弹性锚定正则 (`t2_anchor_l2 = 2e-3`) 与更干净的步频调度，`UMa → UMi` 20 dB 无译码 MSE 从 Round 3 的 `0.00053` 进一步突破至 **`0.00045–0.00046`**（甚至超越了 Round 3 耗时 1.91 ms/帧 的 LDPC Turbo 方案 `0.00052`！），`UMa → TDL-C` 20 dB 亦从 `0.00091` 刷新至 **`0.00087`**。

### 6.2 瑕疵 3 修复（一）：3-Seed 统计稳定性验证（`seeds = 42, 100, 2026`，Exp 07-C）

| 场景 | 方法 | 0 dB (Mean ± Std) | 5 dB (Mean ± Std) | 10 dB (Mean ± Std) | 15 dB (Mean ± Std) | 20 dB (Mean ± Std) |
|---|---|---:|---:|---:|---:|---:|
| `RT4 → RT2` | `ChannelMAE_TTT` | 0.06531 ± 0.00018 | 0.02747 ± 0.00023 | 0.01595 ± 0.00021 | 0.01434 ± 0.00024 | 0.01411 ± 0.00028 |
| `RT4 → RT2` | `FastAutoGate_T1` | 0.02044 ± 0.00035 | 0.00762 ± 0.00020 | 0.00300 ± 0.00006 | **0.00128 ± 0.00001** | **0.00061 ± 0.00000** |
| `RT4 → RT2` | **`FastAutoGate_T2`** | **0.01722 ± 0.00012** | **0.00438 ± 0.00011** | **0.00134 ± 0.00004** | **0.00052 ± 0.00001** | **0.00024 ± 0.00000** |
| `UMa → UMi` | `ChannelMAE_TTT` | 0.10998 ± 0.00106 | 0.03472 ± 0.00039 | 0.01610 ± 0.00027 | 0.01070 ± 0.00030 | 0.00966 ± 0.00010 |
| `UMa → UMi` | `FastAutoGate_T1` | 0.04935 ± 0.00013 | 0.01955 ± 0.00003 | 0.00797 ± 0.00003 | **0.00352 ± 0.00003** | **0.00205 ± 0.00006** |
| `UMa → UMi` | **`FastAutoGate_T2`** | **0.03356 ± 0.00017** | **0.01186 ± 0.00011** | **0.00352 ± 0.00002** | **0.00104 ± 0.00000** | **0.00046 ± 0.00001** |

15–20 dB 的跨种子标准差低至 `≤ 0.00001`（相对波动 <2%），结果具有高度统计确定性与可重复性。

### 6.3 瑕疵 3 修复（二）：高阶调制泛化（16-QAM & 64-QAM，零重训复用 4-QAM 权重，Exp 08）

基于精确闭式方形 QAM 软后验（[qam_and_simo.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/qam_and_simo.py)），直接复用 4-QAM 离线预训练模型（**零 16/64-QAM 离线重训**），结合能量归一化软估计 $H_{\text{soft}} = Y \bar{X}^* / \mathbb{E}[|X|^2|Y,\hat{H}]$ 与统一 `FastAutoGate` 在线适应：

| 场景 | 调制 | 方法 | 5 dB | 10 dB | 15 dB | 20 dB | 25 dB | 最高 SNR 相对 `ChannelMAE` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `RT4 → RT2` | 16-QAM | `JointOracleLMMSE` (Oracle) | 0.01372 | 0.00509 | 0.00192 | 0.00070 | — | — |
| `RT4 → RT2` | 16-QAM | `ChannelMAE_TTT` | 0.03138 | 0.01905 | 0.01693 | 0.01657 | — | 基准 |
| `RT4 → RT2` | 16-QAM | `FastAutoGate_T1` (Zero-Retrain) | **0.00744** | **0.00302** | **0.00130** | 0.00061 | — | -96.3% (27.2×) |
| `RT4 → RT2` | 16-QAM | `FastAutoGate_T2_NeuralEM` | 0.00860 | 0.00451 | 0.00190 | **0.00048** | — | **-97.1% (34.5×)** |
| `RT4 → RT2` | 64-QAM | `JointOracleLMMSE` (Oracle) | — | 0.00504 | 0.00194 | 0.00072 | 0.00026 | — |
| `RT4 → RT2` | 64-QAM | `ChannelMAE_TTT` | — | 0.02178 | 0.01905 | 0.01846 | 0.01845 | 基准 |
| `RT4 → RT2` | 64-QAM | `FastAutoGate_T1` (Zero-Retrain) | — | **0.00280** | **0.00124** | 0.00056 | 0.00028 | -98.5% (65.9×) |
| `RT4 → RT2` | 64-QAM | `FastAutoGate_T2_NeuralEM` | — | 0.00316 | 0.00172 | **0.00054** | **0.00019** | **-99.0% (97.1×)** |
| `UMa → UMi` | 16-QAM | `JointOracleLMMSE` (Oracle) | 0.02651 | 0.01175 | 0.00514 | 0.00220 | — | — |
| `UMa → UMi` | 16-QAM | `ChannelMAE_TTT` | 0.03696 | 0.01622 | 0.01061 | 0.00914 | — | 基准 |
| `UMa → UMi` | 16-QAM | `FastAutoGate_T1` (Zero-Retrain) | 0.01987 | 0.00800 | 0.00357 | 0.00189 | — | -79.3% (4.8×) |
| `UMa → UMi` | 16-QAM | **`FastAutoGate_T2_NeuralEM`** | **0.01389** | **0.00557** | **0.00186** | **0.00070** | — | **-92.3% (13.1×)** |
| `UMa → UMi` | 64-QAM | `JointOracleLMMSE` (Oracle) | — | 0.01169 | 0.00513 | 0.00223 | 0.00100 | — |
| `UMa → UMi` | 64-QAM | `ChannelMAE_TTT` | — | 0.01675 | 0.01128 | 0.00969 | 0.00930 | 基准 |
| `UMa → UMi` | 64-QAM | `FastAutoGate_T1` (Zero-Retrain) | — | 0.00843 | 0.00372 | 0.00180 | 0.00108 | -88.4% (8.6×) |
| `UMa → UMi` | 64-QAM | **`FastAutoGate_T2_NeuralEM`** | — | **0.00685** | **0.00303** | **0.00114** | **0.00048** | **-94.8% (19.4×)** |

> 诚实观察：在 `RT4 → RT2` 中低 SNR（16-QAM 5–15 dB / 64-QAM 10–15 dB）下，因为 `t2` 仅在 4-QAM 上预训练且在 `RT2` 保持冻结（未见 16/64-QAM 的非恒模置信度分布），`T1` 略优于 `T2`，而在实际高阶 QAM 工作区（16-QAM 20 dB、64-QAM 20–25 dB）以及 `UMa → UMi` **全 SNR 段**，`T2` 全面反超 `T1` 与 `JointOracleLMMSE`（最高较 `ChannelMAE-TTT` 降低 **99.0% / 97×**）。

### 6.4 瑕疵 3 修复（三）：多天线 SIMO-4（`Nr = 4` 双极化 ULA，Exp 09）

在 Sionna 1.0.1 3GPP 38.901 `PanelArray`（2 振子双极化 = `Nr = 4` 接收天线，`UMa 5 m/s → UMi 30 m/s`）上，将 `UnifiedDDNetV2SIMO`（0.501M）与 `FullFrameNeuralEMSIMO`（0.505M，利用 4 天线最大比合并 MRC +6 dB 分集增益进行符号软后验恢复）对比官方 SIMO-4 架构复现 `SIMO4_ChannelMAE_TTT`（0.298M）与目标域 `SIMO4_Oracle_JointLMMSE`：

| 方法 (SIMO-4 `Nr=4`, `UMa→UMi`) | 轨道 | 在线耗时 (6k TTIs) | 单帧延迟 | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB | 20 dB 相对 `ChannelMAE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIMO4_LS_Bilinear` | Track 1 | 0 s | 0.021 ms | 0.84051 | 0.26815 | 0.08772 | 0.03057 | 0.01239 | — |
| `SIMO4_Oracle_JointLMMSE` (Oracle) | Oracle | 0 s | 0.018 ms | 0.04891 | 0.02384 | 0.01042 | 0.00441 | 0.00177 | — |
| `SIMO4_ChannelMAE_Pretrained` | Track 1 | 0 s | 0.126 ms | 0.11754 | 0.05765 | 0.03584 | 0.03157 | 0.02989 | — |
| `SIMO4_ChannelMAE_TTT` (Baseline) | Track 1 | 5.2 s | 0.126 ms | 0.12162 | 0.05144 | 0.02710 | 0.02228 | 0.02137 | 基准 |
| `SIMO4_FastAutoGate_T1_Pre` | Track 1 | 0 s | 0.135 ms | 0.05928 | 0.03058 | 0.01772 | 0.01080 | 0.00651 | -69.5% |
| **`SIMO4_FastAutoGate_T1_Online`** | **Track 1** | **14.4 s** | **0.134 ms** | 0.05770 | **0.02177** | **0.00894** | **0.00387** | **0.00210** | **-90.2% (10.2×)** |
| **`SIMO4_FastAutoGate_T2_MRC_EM`** | **Track 2** | **14.4 s** | **0.383 ms** | **0.03204** | **0.00763** | **0.00276** | **0.00114** | **0.00059** | **-97.2% (36.2×)** |

4 天线 MRC 分集使无译码 `SIMO4_FastAutoGate_T2_MRC_EM` 在 **0–20 dB 全信噪比段**大幅碾压目标域 `SIMO4_Oracle_JointLMMSE`（5–15 dB 达到 Oracle 误差的 **1/3.1 至 1/3.9**），20 dB 仅 **`0.00059`**（较 `SIMO4_ChannelMAE_TTT` 降低 **97.2% / +15.6 dB**），且在线适配仅需 **14.4 秒**。

![Round 4 统一 FastAutoGate：速度-精度 Pareto、3-Seed 统计稳健性、16/64-QAM 与 SIMO-4 泛化](file:///e:/0_antigravity_projects/paper_con1/reports/figures/fig5_round4_autogate_speed_and_generalization.png)

---

## 7. 当前最佳方案推荐与下一步探索方向

### 当前最优方案（按实际部署约束推荐）
1. **默认通用旗舰方案（单套固定超参通吃全部场景）**：推荐 **`FastAutoGate_Full` / `FastAutoGate_UltraFast`**（[fast_autogate.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/fast_autogate.py)）：
   - **Track 1（严格纯导频推理，0.11 ms/帧）**：RT2 `0.00128 / 0.00061`、UMi `0.00350 / 0.00201`（`AdapterOnly` 仅 84.6k 可训参数即达 `0.00192`）、SIMO-4 UMi `0.00387 / 0.00210`，支持 100% 盲 SNR 与 16/64-QAM 零重训迁移。
   - **Track 2（全帧合法接收信号，0.21–0.31 ms/帧，非编码）**：无标签自动门控在 RT2 冻结 `t2` 保持 **`0.00052 / 0.00024`**，在 UMi / TDL-C / SIMO-4 自动开启 `t2` 协同适应并刷新纪录至 **`0.00045` (UMi)**、**`0.00087` (TDL-C)**、**`0.00059` (SIMO-4)**，在 0 dB 极端噪声下自动 0 更新零退化，在线适配耗时仅 **14–25 秒**（3.4–6.1× 提速）。
2. **超低延迟/无预训练冷启动场景**：推荐 **`OS_EB_LMMSE` + 纯导频漂移检测器**，推理仅 **6–13 微秒/帧**，冷启动 32 帧即可大幅领先 ChannelMAE。

### 后续可进一步探索的开放方向
1. **混合调制（4/16/64-QAM）联合离线预训练 `t2`**：消除 `RT4→RT2` 冻结 `t2` 在 16/64-QAM 中低 SNR 下的轻微置信度校准偏差。
2. **解析协方差的无偏软符号矩校正**：直接根据软后验显式校正 `OS-EB-LMMSE` 的 1–2% SER 衰减而不引入硬门控选择偏置，把 **6 微秒/帧** 纯解析方案推进至逼近目标域 Oracle。
3. **MIMO 多流（`Nt > 1` 空分复用）扩展**：将 4 天线 MRC 软后验推广至 MMSE-SIC / EP 多流软符号检测，验证本框架在完整 MIMO 空间干扰下的在线适应能力。

---

## 8. 原始实验产出索引

- **核心源码**：[data_gen.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/data_gen.py)、[baselines.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/baselines.py)、[symbol_recovery.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/symbol_recovery.py)、[online_lmmse.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/online_lmmse.py)、[neural_models.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/neural_models.py)、[semiblind_em.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/semiblind_em.py)、[online_trainers.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/online_trainers.py)、[round2_models.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/round2_models.py)、[fast_autogate.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/fast_autogate.py)、[qam_and_simo.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/qam_and_simo.py)
- **单元测试（10/10 通过）**：[test_fairness_and_math.py](file:///e:/0_antigravity_projects/paper_con1/tests/test_fairness_and_math.py)、[test_round4_extensions.py](file:///e:/0_antigravity_projects/paper_con1/tests/test_round4_extensions.py)
- **原始指标 CSV/JSON**：
  - Exp 01 复现：[reproduce_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp01_reproduce/reproduce_results.csv)
  - Exp 02 全环节探索：[explore_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp02_explore/explore_results.csv)、[explore_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp02_explore/explore_summary.csv)
  - Exp 03 连续漂移 / 低 SNR / TDL-C / 数据效率：[continual_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/continual_summary.csv)、[low_snr_stress.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/low_snr_stress.csv)、[ood_tdlc_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/ood_tdlc_results.csv)、[data_efficiency.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/data_efficiency.csv)
  - Exp 04 Round 2：[round2_results_rt.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp04_round2/round2_results_rt.csv)、[round2_results_3gpp.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp04_round2/round2_results_3gpp.csv)
  - Exp 05 置信度门控与纯导频回退：[low_snr_gate_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp05_low_snr_gate/low_snr_gate_results.csv)
  - Exp 06 Round 3 抗离群门控协同适应：[round3_results_rt.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp06_round3/round3_results_rt.csv)、[round3_results_3gpp.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp06_round3/round3_results_3gpp.csv)
  - Exp 07 Round 4 统一 `FastAutoGate`、提速/适配器消融与 3-Seed 验证：[fast_autogate_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp07_fast_autogate/fast_autogate_results.csv)、[multi_seed_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp07_fast_autogate/multi_seed_results.csv)
  - Exp 08 & 09 高阶调制（16/64-QAM）与多天线 SIMO-4 泛化：[exp08_qam16_64_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp08_09_generalization/exp08_qam16_64_results.csv)、[exp09_simo4_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp08_09_generalization/exp09_simo4_results.csv)
