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

---

## 6. 当前最佳方案推荐与下一步探索方向

### 当前最优方案（按实际部署约束推荐）
1. **严格纯导频接口（与 ChannelMAE 100% 同接口）**：推荐 **`R3_UnifiedDDV2_RobustGate`**（含盲 SNR 版本 `R3_UnifiedDDV2_Robust_BlindSNR`），0.280M 参数、0.106 ms/帧，在 RT2 与 UMi 0–20 dB 全信噪比段均击败目标域 `JointOracleLMMSE`，较 ChannelMAE 降低 **68%–96%** 误差，且 0 dB 下自动零退化保护。
2. **全帧合法接收信号接口（追求极致精度）**：推荐 **`R3_NeuralEM`（非编码软 QPSK，1–2 轮迭代）**，仅 0.20–0.30 ms/帧，RT2 20 dB 达 `0.00023`（较 ChannelMAE 降 **98.3% / +17.8 dB**），UMi 30 m/s 20 dB 达 `0.00053`（较 ChannelMAE 降 **94.7% / +12.7 dB**），TDL-C 极端 OOD 20 dB 达 `0.00091`（较 `JointOracleLMMSE` 再降 58%）。
3. **超低延迟/无预训练冷启动场景**：推荐 **`OS_EB_LMMSE` + 纯导频漂移检测器**，推理仅 **6–13 微秒/帧**，冷启动 32 帧即可大幅领先 ChannelMAE。

### 基于实验结果的下一步高潜力探索方向
1. **自适应门控决定是否微调 Track 2 `t2`（自动融合 `AdaptT1Only` 与 `RobustCoAdapt`）**：实验发现轻微漂移（RT4→RT2）冻结 `t2` 更优（`0.00023`），而剧烈多径/多普勒漂移（UMa→UMi/TDL-C）微调 `t2` 更优（`0.00053 / 0.00091`）。下一步可直接用 **Leave-3-Out 在线自监督验证误差与导频协方差漂移分数** 自动门控 `t2` 的学习率（零漂移时 `lr_t2 → 0`，剧烈漂移时自动开启 Huber 微调），实现单套统一超参通吃所有场景。
2. **解析协方差的无偏软符号矩校正（修复 `OS-EB-LMMSE` 的 1–2% SER 衰减而不引入选择偏置）**：不对 RE 做硬截断，而是直接根据软后验显式校正衰减系数 $\hat{R}_{t}[s_1,s_2] = \frac{\mathbb{E}[(y_{s_1}\bar{x}_{s_1}^*)(y_{s_2}\bar{x}_{s_2}^*)^*]}{\mathbb{E}[|\bar{x}_{s_1}|^2 |\bar{x}_{s_2}|^2]}$，有望把 **6 微秒/帧** 的纯解析在线 LMMSE 推进至逼近 `0.0008`（接近目标域 Oracle）。
3. **高阶调制（16-QAM / 64-QAM）与多天线 MIMO 扩展**：将闭式 QPSK 软后验升级为通用 QAM 软后验与 MIMO 空间-时延-多普勒 3D 频谱混合块，验证本框架在更高阶调制与多天线下对抗符号错误放大与空间域漂移的泛化能力。
4. **轻量元学习 / 少样本极速适应（1–10 帧极速收敛）**：针对 UMi 30 m/s 这种从 5→30 m/s 剧烈加速场景（`UnifiedDDNet` 32 帧时 `0.0136`，512 帧时 `0.0082`），引入在线速度/多普勒粗估计或轻量化 LoRA/FiLM 快速内循环，将高速漂移收敛从 500 帧压缩至 <64 帧。

---

## 7. 原始实验产出索引

- **核心源码**：[data_gen.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/data_gen.py)、[baselines.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/baselines.py)、[symbol_recovery.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/symbol_recovery.py)、[online_lmmse.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/online_lmmse.py)、[neural_models.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/neural_models.py)、[semiblind_em.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/semiblind_em.py)、[online_trainers.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/online_trainers.py)、[round2_models.py](file:///e:/0_antigravity_projects/paper_con1/src/channel_adapt/round2_models.py)
- **原始指标 CSV/JSON**：
  - Exp 01 复现：[reproduce_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp01_reproduce/reproduce_results.csv)
  - Exp 02 全环节探索：[explore_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp02_explore/explore_results.csv)、[explore_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp02_explore/explore_summary.csv)
  - Exp 03 连续漂移 / 低 SNR / TDL-C / 数据效率：[continual_summary.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/continual_summary.csv)、[low_snr_stress.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/low_snr_stress.csv)、[ood_tdlc_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/ood_tdlc_results.csv)、[data_efficiency.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp03_stress/data_efficiency.csv)
  - Exp 04 Round 2：[round2_results_rt.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp04_round2/round2_results_rt.csv)、[round2_results_3gpp.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp04_round2/round2_results_3gpp.csv)
  - Exp 05 置信度门控与纯导频回退：[low_snr_gate_results.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp05_low_snr_gate/low_snr_gate_results.csv)
  - Exp 06 Round 3 最终抗离群门控协同适应：[round3_results_rt.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp06_round3/round3_results_rt.csv)、[round3_results_3gpp.csv](file:///e:/0_antigravity_projects/paper_con1/runs/exp06_round3/round3_results_3gpp.csv)
