"""Generate complete publication-grade paper figure suite covering E1 through E9 (Fig. 6-15 equivalents)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.9,
    "lines.markersize": 5.5,
})


def mavg(x, w=12):
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def main():
    fig_dir = Path("reports/paper_figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    d_e16 = Path("runs/paper_e1_e6")
    d_e2 = Path("runs/paper_e2_key_insight")
    d_e3 = Path("runs/paper_e3_task_aligned")
    d_e4589 = Path("runs/paper_e4_e5_e8_e9")
    d_e7 = Path("runs/paper_e7_overall")

    # =========================================================================
    # Fig 1: E1 Motivation (Domain Shift Degradation + Supervision Quality)
    # =========================================================================
    df_sup = pd.read_csv(d_e16 / "e1_supervision_quality.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # (a) Source (UMa) vs Target (UMi, TDL-C) MSE degradation
    ax = axes[0]
    for dom, ls in [("UMa", "--"), ("UMi", "-"), ("TDL-C", ":")]:
        for m, col, mk, lbl_m in [
            ("ChannelMAE_Pretrained", "#ff7f0e", "o", "ChannelMAE"),
            ("Ours_T1_Pretrained", "#1f77b4", "s", "T1 (Pilot-Only)"),
            ("Ours_T2_Pretrained_2Iter", "#00008b", "^", "T2 (Full-Frame)"),
        ]:
            sub = df_sup[(df_sup["base"] == "uma_to_umi") & (df_sup["domain"] == dom) & (df_sup["method"] == m)].sort_values("snr_db")
            if len(sub) > 0:
                ax.semilogy(sub["snr_db"], sub["ch_mse"], color=col, linestyle=ls, marker=mk, label=f"{lbl_m} ({dom})")
    ax.set_title("(a) Domain-Shift MSE Degradation (Pretrained on UMa)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Channel Estimation Complex MSE")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.2, ncol=2, loc="lower left")

    # (b) Intermediate Supervision Quality: Channel MSE vs Symbol SER (UMi & TDL-C @ 10 & 15 dB)
    ax = axes[1]
    cases = [("UMi", 10.0), ("UMi", 15.0), ("TDL-C", 10.0), ("TDL-C", 15.0)]
    x = np.arange(len(cases))
    bw = 0.24
    for i, (m, col, lbl) in enumerate([
        ("ChannelMAE_Pretrained", "#ff7f0e", "ChannelMAE Pretrained"),
        ("Ours_T1_Pretrained", "#1f77b4", "Ours T1 Pretrained"),
        ("Ours_T2_Pretrained_2Iter", "#00008b", "Ours T2 Pretrained (2-Iter)"),
    ]):
        sers = []
        for dom, sv in cases:
            sub = df_sup[(df_sup["base"] == "uma_to_umi") & (df_sup["domain"] == dom) & (df_sup["method"] == m) & (df_sup["snr_db"] == sv)]
            sers.append(float(sub["data_ser"].values[0]) * 100.0)
        bars = ax.bar(x + (i - 1) * bw, sers, width=bw, color=col, label=lbl, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, sers):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n{int(s)} dB" for d, s in cases])
    ax.set_ylabel("Recovered Data Symbol Error Rate (SER %)")
    ax.set_ylim(0, 10.2)
    ax.set_title("(b) Intra-Frame Refinement Reduces Online Supervision SER", fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig1_e1_motivation.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig 2: E2 Key Insight — 4-Group Controlled Bidirectional Synergy (Fig 7)
    # =========================================================================
    df_e2 = pd.read_csv(d_e2 / "e2_eval_results.csv")
    with open(d_e2 / "e2_causal_curves.json") as f:
        c_e2 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6))
    g_style = [
        ("Frozen", "#7f7f7f", "--", "Frozen (No Online Update)"),
        ("Independent_Adapt", "#d62728", "-.", "Independent Adapt (T1->T1)"),
        ("Refinement_Assisted", "#1f77b4", "-", "Refinement-Assisted (T2->T1, T2 Frozen)"),
        ("Joint_Adapt", "#00008b", "-", "Joint Adapt (Full Closed Loop)"),
    ]

    # (a) Causal T1 curve on UMi 5 dB online
    ax = axes[0, 0]
    for g, col, ls, lbl in g_style:
        y = mavg(c_e2["umi_5db_online"][g]["batch_mses_t1"], w=8)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_title("(a) Causal Online T1 MSE on UMa -> UMi (5 dB Stream)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=7.8, loc="upper right")

    # (b) 3-Seed Held-Out MSE on UMi 5 dB online (T1 & T2 @ 15 & 20 dB)
    ax = axes[0, 1]
    b_grps = [("T1 @ 10dB", "T1", 10.0), ("T1 @ 15dB", "T1", 15.0), ("T1 @ 20dB", "T1", 20.0), ("T2 @ 15dB", "T2", 15.0), ("T2 @ 20dB", "T2", 20.0)]
    xb = np.arange(len(b_grps))
    bw = 0.19
    for idx_g, (g, col, _, lbl) in enumerate(g_style):
        ms, ss = [], []
        for _, est, sv in b_grps:
            sub = df_e2[(df_e2["shift"] == "umi_5db_online") & (df_e2["group"] == g) & (df_e2["estimator"] == est) & (df_e2["snr_db"] == sv)]["complex_mse"]
            ms.append(float(sub.mean())); ss.append(float(sub.std(ddof=0)))
        ax.bar(xb + (idx_g - 1.5) * bw, ms, yerr=ss, width=bw, color=col, capsize=2.5, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in b_grps])
    ax.set_ylabel("Held-Out Complex MSE (3-Seed Mean ± Std)")
    ax.set_title("(b) E2 UMi 5 dB Stream: T2->T1 Cuts T1 Error -47% & T2 -27%", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")

    # (c) Causal T2 curve on UMa -> TDL-C (OOD)
    ax = axes[1, 0]
    for g, col, ls, lbl in g_style:
        y = mavg(c_e2["uma_to_tdlc"][g]["batch_mses_t2"], w=8)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_title("(c) Causal Online T2 MSE on Unseen OOD UMa -> TDL-C", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
    ax.set_ylabel("Causal Pre-Update T2 Complex MSE (Fixed 2-Iter)")
    ax.legend(fontsize=7.8, loc="upper right")

    # (d) Held-Out T2 SNR curves on UMa -> TDL-C (Fixed 2-Iter, 3-seed)
    ax = axes[1, 1]
    for g, col, ls, lbl in g_style:
        sub = df_e2[(df_e2["shift"] == "uma_to_tdlc") & (df_e2["group"] == g) & (df_e2["estimator"] == "T2")]
        agg = sub.groupby("snr_db")["complex_mse"].mean().sort_index()
        ax.semilogy(agg.index, agg.values, color=col, linestyle=ls, marker="o", label=lbl)
    ax.set_title("(d) E2 UMa -> TDL-C Held-Out T2 MSE (Joint Beats All SNRs)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Held-Out T2 Complex MSE (Fixed 2-Iter)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.8, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig2_e2_key_insight.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig 3: E3 Task-Aligned Learning (Fig 8-9)
    # =========================================================================
    df_e3 = pd.read_csv(d_e3 / "e3_task_aligned_results.csv")
    with open(d_e3 / "e3_causal_curves.json") as f:
        c_e3 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
    # (a) 3-Seed T1 MSE comparison: Frozen vs Auxiliary vs Direct vs Unified
    ax = axes[0]
    grps3 = [("RT2\n15dB", "rt4_to_rt2", 15.0), ("RT2\n20dB", "rt4_to_rt2", 20.0), ("UMi\n15dB", "uma_to_umi", 15.0), ("UMi\n20dB", "uma_to_umi", 20.0)]
    x3 = np.arange(len(grps3))
    bw3 = 0.16
    m3_spec = [
        ("Frozen", "#7f7f7f", "Frozen"),
        ("Auxiliary_Learning", "#d62728", "Auxiliary Learning (Shared)"),
        ("Direct_Learning", "#1f77b4", "Direct Learning (Shared)"),
        ("Unified_Learning", "#2ca02c", "Unified (Random2+SNR)"),
        ("Unified_FixedPilot", "#00008b", "Unified (FixedPilot [3,10])"),
    ]
    for idx_m, (md, col, lbl) in enumerate(m3_spec):
        ms, ss = [], []
        for _, sh, sv in grps3:
            sub = df_e3[(df_e3["shift"] == sh) & (df_e3["mode"] == md) & (df_e3["estimator"] == "T1") & (df_e3["snr_db"] == sv)]["complex_mse"]
            ms.append(float(sub.mean())); ss.append(float(sub.std(ddof=0)))
        ax.bar(x3 + (idx_m - 2.0) * bw3, ms, yerr=ss, width=bw3, color=col, capsize=2, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 3e-2)
    ax.set_xticks(x3)
    ax.set_xticklabels([g[0] for g in grps3])
    ax.set_ylabel("Held-Out T1 Complex MSE (3-Seed)")
    ax.set_title("(a) Auxiliary vs. Direct vs. Unified Task-Aligned Learning", fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2, loc="upper left")

    # (b) Causal online curve on UMa -> UMi
    ax = axes[1]
    for md, col, ls, lbl in [
        ("Auxiliary_Learning", "#d62728", "--", "Auxiliary Learning (MAE Head)"),
        ("Direct_Learning", "#1f77b4", "-.", "Direct Learning (Shared Encoder)"),
        ("Unified_Learning", "#2ca02c", "-", "Unified (Random-2Sym + SNR Inj)"),
        ("Unified_FixedPilot", "#00008b", "-", "Unified (Fixed-Pilot [3,10])"),
    ]:
        y = mavg(c_e3["uma_to_umi"][md]["batch_mses_t1"], w=10)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_title("(b) Causal Online Convergence on UMa -> UMi (10-15 dB)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=8.0, loc="upper right")
    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig3_e3_task_aligned.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig 4: E4 Reliability + E5 Data Efficiency (Fig 10-12)
    # =========================================================================
    df_4a = pd.read_csv(d_e4589 / "e4a_low_snr_reliability.csv")
    df_4b = pd.read_csv(d_e4589 / "e4b_t2_policy_ablation.csv")
    df_e5 = pd.read_csv(d_e4589 / "e5_data_efficiency.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) E4A: Low-SNR 0 dB & 5 dB Protection (T2 @ 15 dB test)
    ax = axes[0]
    cases4a = [("RT2\n0dB On", "rt2_0db_online"), ("RT2\n5dB On", "rt2_5db_online"), ("UMi\n0dB On", "umi_0db_online"), ("UMi\n5dB On", "umi_5db_online")]
    x4 = np.arange(len(cases4a))
    bw4 = 0.20
    for i, (m, col, lbl) in enumerate([
        ("Frozen", "#7f7f7f", "Frozen"),
        ("Ungated_NoProtect", "#d62728", "Ungated (No Protect)"),
        ("ConfGate_NoOutlier", "#ff7f0e", "ConfGate Only"),
        ("Full_FastAutoGate", "#00008b", "Full FastAutoGate"),
    ]):
        vals = [float(df_4a[(df_4a["case"] == c) & (df_4a["method"] == m) & (df_4a["estimator"] == "T2") & (df_4a["snr_db"] == 15.0)]["complex_mse"].values[0]) for _, c in cases4a]
        ax.bar(x4 + (i - 1.5) * bw4, vals, width=bw4, color=col, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(4.5e-4, 2.2e-2)
    ax.set_xticks(x4)
    ax.set_xticklabels([c[0] for c in cases4a])
    ax.set_ylabel("Held-Out T2 MSE at 15 dB")
    ax.set_title("(a) E4A: 0 dB & 5 dB Online Reliability Protection", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left")

    # (b) E4B: T2 Update Policy @ FIXED num_em_iters=2 (20 dB test)
    ax = axes[1]
    cases4b = [("RT2\n10-15dB", "rt4_to_rt2"), ("UMi\n10-15dB", "uma_to_umi"), ("TDL-C\n10-15dB", "uma_to_tdlc"), ("UMi\n5dB On", "umi_5db_online")]
    x4b = np.arange(len(cases4b))
    bw4b = 0.24
    for i, (pol, col, lbl) in enumerate([
        ("Always_Freeze_T2", "#1f77b4", "Always Freeze T2 (em=2)"),
        ("Always_Update_T2", "#d62728", "Always Update T2 (em=2)"),
        ("AutoDrift_T2", "#00008b", "AutoDrift T2 (Ours, em=2)"),
    ]):
        vals = [float(df_4b[(df_4b["case"] == c) & (df_4b["policy"] == pol) & (df_4b["eval_em_iters"] == 2) & (df_4b["snr_db"] == 20.0)]["complex_mse"].values[0]) for _, c in cases4b]
        ax.bar(x4b + (i - 1) * bw4b, vals, width=bw4b, color=col, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_xticks(x4b)
    ax.set_xticklabels([c[0] for c in cases4b])
    ax.set_ylabel("Held-Out T2 MSE at 20 dB (Fixed 2-Iter)")
    ax.set_title("(b) E4B: T2 Update Policy (Fixed Compute)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")

    # (c) E5: Data Efficiency (32..10,000 TTIs @ 15 dB)
    ax = axes[2]
    for sh, ls, tag in [("rt4_to_rt2", "-", "RT2"), ("uma_to_umi", "--", "UMi")]:
        for m, col, mk, lbl_m in [
            ("ChannelMAE_TTT", "#ff7f0e", "o", "ChannelMAE-TTT"),
            ("Ours_T1", "#1f77b4", "s", "Ours-T1"),
            ("Ours_T2", "#00008b", "^", "Ours-T2"),
        ]:
            s = df_e5[(df_e5["shift"] == sh) & (df_e5["method"] == m)].sort_values("n_tti")
            ax.loglog(s["n_tti"], s["mse_15db"], color=col, linestyle=ls, marker=mk, label=f"{lbl_m} ({tag})")
    ax.set_title("(c) E5: Online Data Efficiency (15 dB Test)", fontweight="bold")
    ax.set_xlabel("Unlabeled Online TTIs")
    ax.set_ylabel("Held-Out Complex MSE (15 dB)")
    ax.set_ylim(2.5e-4, 2.5e-2)
    ax.legend(fontsize=7.0, ncol=2, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig4_e4_e5_reliability_efficiency.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig 5: E6 Offline + E7 Overall Performance (Indep Test) + 5G LDPC BER/BLER
    # =========================================================================
    df_e6 = pd.read_csv(d_e16 / "e6_offline_performance.csv")
    df_e7 = pd.read_csv(d_e7 / "e7_overall_mse.csv")
    df_ber = pd.read_csv(d_e7 / "e7_ber_bler.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2))

    # (a) E6 Offline Source Performance (UMa)
    ax = axes[0, 0]
    for m, col, ls, mk, lbl in [
        ("LS_Bilinear", "#999999", ":", "x", "LS (Bilinear)"),
        ("ChannelMAE_Pretrained", "#ff7f0e", "-", "o", "ChannelMAE"),
        ("ALMMSE_SourceOracle", "#7f7f7f", "--", "s", "ALMMSE (Oracle)"),
        ("JointLMMSE_SourceOracle", "#111111", "-.", "^", "Joint LMMSE (Oracle)"),
        ("Ours_T1_Pretrained", "#1f77b4", "-", "*", "Ours-T1 (Pilot-Only)"),
        ("Ours_T2_Pretrained_2Iter", "#00008b", "-", "p", "Ours-T2 (Full-Frame)"),
    ]:
        sub = df_e6[(df_e6["domain"] == "UMa") & (df_e6["method"] == m)].sort_values("snr_db")
        ax.semilogy(sub["snr_db"], sub["complex_mse"], color=col, linestyle=ls, marker=mk, label=lbl)
    ax.set_title("(a) E6: Offline Source-Domain Performance (UMa 5 m/s)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Complex MSE (NMSE)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.8, loc="lower left")

    # (b) & (c) E7 Overall Comparison on Fresh Independent Test Sets (RT4->RT2 and UMa->UMi)
    e7_spec = [
        ("LS_Bilinear", "#bbbbbb", ":", "x", "LS"),
        ("HA03_Online", "#8c564b", "--", "v", "HA03 (Online)"),
        ("DnCNN_Online", "#e377c2", "--", "d", "DnCNN (Online)"),
        ("ChannelMAE_TTT", "#ff7f0e", "-", "o", "ChannelMAE-TTT"),
        ("PseudoLabel_Online", "#d62728", ":", "P", "Pseudo-Label Online"),
        ("ALMMSE_TargetOracle", "#666666", "--", "s", "ALMMSE (Oracle)"),
        ("Supervised_Online_Oracle", "#2ca02c", "-.", "^", "Supervised Oracle (T1)"),
        ("SoftEM_Classical", "#17becf", "--", "h", "SoftEM Classical (T2)"),
        ("Ours_T1_Online", "#1f77b4", "-", "*", "Ours-T1 Online (Pilot)"),
        ("Ours_T2_Online", "#00008b", "-", "p", "Ours-T2 Online (Full)"),
    ]
    for ax, (sh, title) in zip([axes[0, 1], axes[1, 0]], [
        ("rt4_to_rt2", "(b) E7: Overall RT4 -> RT2 (Indep. Test, 3-Seed)"),
        ("uma_to_umi", "(c) E7: Overall UMa -> UMi (Indep. Test, 3-Seed)"),
    ]):
        for m, col, ls, mk, lbl in e7_spec:
            sub = df_e7[(df_e7["shift"] == sh) & (df_e7["eval_split"] == "indep") & (df_e7["method"] == m)]
            if len(sub) == 0:
                continue
            agg = sub.groupby("snr_db")["complex_mse"].mean().sort_index()
            ax.semilogy(agg.index, agg.values, color=col, linestyle=ls, marker=mk, label=lbl)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Test SNR (dB)")
        ax.set_ylabel("Complex MSE (NMSE)")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(fontsize=7.0, ncol=2, loc="lower left", framealpha=0.92)

    # (d) E7 End-to-End 5G LDPC (658/1024) Coded BLER on Independent UMa -> UMi
    ax = axes[1, 1]
    for m, col, ls, mk, lbl in [
        ("LS_Bilinear", "#999999", ":", "x", "LS"),
        ("HA03_Online", "#8c564b", "--", "v", "HA03 Online"),
        ("DnCNN_Online", "#e377c2", "--", "d", "DnCNN Online"),
        ("ChannelMAE_TTT", "#ff7f0e", "-", "o", "ChannelMAE-TTT"),
        ("ALMMSE_TargetOracle", "#555555", "--", "s", "ALMMSE Oracle"),
        ("Ours_T1_Online", "#1f77b4", "-", "*", "Ours-T1 Online"),
        ("Ours_T2_Online", "#00008b", "-", "p", "Ours-T2 Online"),
        ("Perfect_CSI", "#111111", "-.", "^", "Perfect CSI Bound"),
    ]:
        sub = df_ber[(df_ber["shift"] == "uma_to_umi") & (df_ber["method"] == m)].sort_values("snr_db")
        if len(sub) > 0:
            # Clamp 0 BLER to 5e-4 for log visibility
            vals = np.maximum(sub["coded_bler"].values, 5e-4)
            ax.semilogy(sub["snr_db"], vals, color=col, linestyle=ls, marker=mk, label=lbl)
    ax.set_title("(d) E7: 5G LDPC (658/1024) Coded BLER (UMa -> UMi Indep.)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Coded Block Error Rate (BLER, floor=5e-4)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig5_e6_e7_overall_and_ber.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig 6: E8 Continual 4-City + E9 Generalization (16/64-QAM & SIMO-4)
    # =========================================================================
    with open(d_e4589 / "e8_continual_curves.json") as f:
        c_e8 = json.load(f)
    df_qam = pd.read_csv(d_e4589 / "e9a_qam_with_frozen.csv")
    df_simo = pd.read_csv(d_e4589 / "e9b_simo4_with_frozen.csv")
    df_simo_base = pd.read_csv("runs/exp08_09_generalization/exp09_simo4_results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))

    # (a) E8 Continual 4-City
    ax = axes[0]
    n_b = len(c_e8["ChannelMAE_TTT"])
    seg = n_b // 4
    for m, col, ls, lbl in [
        ("ChannelMAE_TTT", "#ff7f0e", "-", "ChannelMAE-TTT"),
        ("Frozen_T1", "#7f7f7f", "--", "Ours-T1 Frozen"),
        ("Ours_T1", "#1f77b4", "-", "Ours-T1 Online"),
        ("Frozen_T2", "#2ca02c", "--", "Ours-T2 Frozen"),
        ("Ours_T2", "#00008b", "-", "Ours-T2 Online"),
    ]:
        y = mavg(c_e8[m], w=10)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(5e-4, 2.5e-1)
    for k, cn in enumerate(["RT3", "RT1", "RT4", "RT2"]):
        ax.axvline(k * seg, color="black", linestyle=":", alpha=0.5)
        ax.text(k * seg + 10, 1.55e-1, cn, fontsize=8.5, fontweight="bold")
    ax.set_title("(a) E8: Continual 4-City Shift (15 dB)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs/batch)")
    ax.set_ylabel("Causal Pre-Update Complex MSE")
    ax.legend(fontsize=7.3, loc="lower left")

    # (b) E9A: 16-QAM & 64-QAM (Frozen vs Online!)
    ax = axes[1]
    q_grps = [("RT2\n16Q(20)", "rt4_to_rt2", 16, 20.0), ("RT2\n64Q(25)", "rt4_to_rt2", 64, 25.0), ("UMi\n16Q(20)", "uma_to_umi", 16, 20.0), ("UMi\n64Q(25)", "uma_to_umi", 64, 25.0)]
    xq = np.arange(len(q_grps))
    bwq = 0.16
    for i, (m, col, lbl) in enumerate([
        ("ChannelMAE_Frozen", "#ff7f0e", "ChannelMAE Fro"),
        ("Ours_T1_Frozen", "#9ecae1", "Ours-T1 Fro"),
        ("Ours_T1_Online", "#1f77b4", "Ours-T1 On"),
        ("Ours_T2_Frozen", "#9e9ac8", "Ours-T2 Fro"),
        ("Ours_T2_Online", "#00008b", "Ours-T2 On"),
    ]):
        vals = [float(df_qam[(df_qam["shift"] == sh) & (df_qam["qam_order"] == qm) & (df_qam["method"] == m) & (df_qam["snr_db"] == sv)]["complex_mse"].values[0]) for _, sh, qm, sv in q_grps]
        ax.bar(xq + (i - 2.0) * bwq, vals, width=bwq, color=col, label=lbl, edgecolor="black", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_ylim(1.5e-4, 5.5e-2)
    ax.set_xticks(xq)
    ax.set_xticklabels([g[0] for g in q_grps])
    ax.set_ylabel("Held-Out Complex MSE")
    ax.set_title("(b) E9A: 16/64-QAM (Frozen vs. Online)", fontweight="bold")
    ax.legend(fontsize=7.0, ncol=2, loc="upper right")

    # (c) E9B: SIMO-4 (Nr=4) Frozen vs Online
    ax = axes[2]
    for src, m, col, ls, mk, lbl in [
        (df_simo_base, "SIMO4_ChannelMAE_TTT", "#ff7f0e", "-", "o", "SIMO-4 ChannelMAE-TTT"),
        (df_simo_base, "SIMO4_Oracle_JointLMMSE", "#111111", "-.", "^", "SIMO-4 Oracle JointLMMSE"),
        (df_simo, "SIMO4_T1_Frozen", "#9ecae1", "--", "s", "SIMO-4 Ours-T1 Frozen"),
        (df_simo, "SIMO4_T1_Online", "#1f77b4", "-", "*", "SIMO-4 Ours-T1 Online"),
        (df_simo, "SIMO4_T2_Frozen", "#9e9ac8", "--", "d", "SIMO-4 Ours-T2 Frozen"),
        (df_simo, "SIMO4_T2_Online", "#00008b", "-", "p", "SIMO-4 Ours-T2 Online"),
    ]:
        s = src[src["method"] == m].sort_values("snr_db")
        if len(s) > 0:
            ax.semilogy(s["snr_db"], s["complex_mse"], color=col, linestyle=ls, marker=mk, label=lbl)
    ax.set_title("(c) E9B: Multi-Antenna SIMO-4 (Nr=4, UMa->UMi)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Complex MSE (4 Rx Antennas)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.2, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "paper_fig6_e8_e9_continual_generalization.png", dpi=220)
    plt.close()

    print(f"All 6 paper figures saved cleanly to {fig_dir}")


if __name__ == "__main__":
    main()
