"""Generate focused publication-grade figures for Final Supplementary Experiments F1, F2, and F3."""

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


def mavg(x, w=10):
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def main():
    fig_dir = Path("reports/final_figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    d_f1 = Path("runs/final_f1_feedback")
    d_f2 = Path("runs/final_f2_task_aligned")
    d_f3 = Path("runs/final_f3_indep")

    # =========================================================================
    # Fig F1: Core Feedback Mechanism (Independent vs Symbol-Assisted vs Refinement-Assisted)
    # =========================================================================
    df_f1 = pd.read_csv(d_f1 / "f1_eval_results.csv")
    df_sup = pd.read_csv(d_f1 / "f1_supervision_quality.csv")
    with open(d_f1 / "f1_causal_curves.json") as f:
        c_f1 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8))

    # (a) Causal T1 MSE on UMa -> UMi (5 dB stream)
    ax = axes[0, 0]
    for g, col, ls, lbl in [
        ("A_Independent", "#d62728", "-.", "A. Independent (T1 -> R_T1)"),
        ("B_Symbol_Assisted", "#ff7f0e", "--", "B. Symbol-Assisted (T2 -> R_T2)"),
        ("C_Refinement_Assisted", "#00008b", "-", "C. Refinement-Assisted (T2 -> Hybrid R_T2 + H_T2)"),
    ]:
        y = mavg(c_f1["uma_to_umi_5db"][g]["batch_mses_t1"], w=8)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(1.75e-2, 4.3e-2)
    ax.set_title("(a) Causal Online T1 MSE on UMa -> UMi (5 dB Stream)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch, matched update batches)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.95)

    # (b) 3-Independent-Repeat Held-Out Bar Chart on UMa -> UMi (5 dB stream)
    ax = axes[0, 1]
    b_grps = [("T1\n5 dB", "T1", 5.0), ("T1\n10 dB", "T1", 10.0), ("T1\n15 dB", "T1", 15.0), ("T1\n20 dB", "T1", 20.0), ("T2 (Fro)\n15 dB", "T2", 15.0), ("T2 (Fro)\n20 dB", "T2", 20.0)]
    xb = np.arange(len(b_grps))
    bw = 0.19
    for idx_g, (g, col, lbl) in enumerate([
        ("Frozen", "#7f7f7f", "Frozen"),
        ("A_Independent", "#d62728", "A. Independent"),
        ("B_Symbol_Assisted", "#ff7f0e", "B. Symbol-Assisted"),
        ("C_Refinement_Assisted", "#00008b", "C. Refinement-Assisted"),
    ]):
        ms, ss = [], []
        for _, est, sv in b_grps:
            s = df_f1[(df_f1["regime"] == "uma_to_umi_5db") & (df_f1["group"] == g) & (df_f1["estimator"] == est) & (df_f1["snr_db"] == sv)]["complex_mse"]
            ms.append(float(s.mean())); ss.append(float(s.std(ddof=0)))
        ax.bar(xb + (idx_g - 1.5) * bw, ms, yerr=ss, width=bw, color=col, capsize=2.5, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 9e-2)
    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in b_grps])
    ax.set_ylabel("Final Unseen Test MSE (3 Indep. Repeats)")
    ax.set_title("(b) F1 UMi 5 dB Stream: Symbol vs. Continuous Refinement Gain", fontweight="bold")
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")

    # (c) Cross-Regime Comparison @ 15 dB Test (T1 across all 4 regimes)
    ax = axes[1, 0]
    r_grps = [
        ("UMi\n10-15dB", "uma_to_umi_10_15db"),
        ("UMi\n5dB", "uma_to_umi_5db"),
        ("RT2\n10-15dB", "rt4_to_rt2_10_15db"),
        ("RT2\n5dB", "rt4_to_rt2_5db"),
    ]
    xr = np.arange(len(r_grps))
    for idx_g, (g, col, lbl) in enumerate([
        ("Frozen", "#7f7f7f", "Frozen"),
        ("A_Independent", "#d62728", "A. Independent"),
        ("B_Symbol_Assisted", "#ff7f0e", "B. Symbol-Assisted"),
        ("C_Refinement_Assisted", "#00008b", "C. Refinement-Assisted"),
    ]):
        ms, ss = [], []
        for _, reg in r_grps:
            s = df_f1[(df_f1["regime"] == reg) & (df_f1["group"] == g) & (df_f1["estimator"] == "T1") & (df_f1["snr_db"] == 15.0)]["complex_mse"]
            ms.append(float(s.mean())); ss.append(float(s.std(ddof=0)))
        ax.bar(xr + (idx_g - 1.5) * bw, ms, yerr=ss, width=bw, color=col, capsize=2.5, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 3.5e-2)
    ax.set_xticks(xr)
    ax.set_xticklabels([g[0] for g in r_grps])
    ax.set_ylabel("Final Unseen Test T1 MSE at 15 dB")
    ax.set_title("(c) Cross-Regime T1 Comparison (10-15 dB vs. 5 dB Online)", fontweight="bold")
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")

    # (d) Effective Supervision Target MSE Decomposition
    ax = axes[1, 1]
    xs = np.arange(len(r_grps))
    for idx_k, (col_k, col, lbl) in enumerate([
        ("sup_mse_A_RT1", "#d62728", "A: R_T1 = Y/X_hat(T1)"),
        ("sup_mse_B_RT2", "#ff7f0e", "B: R_T2 = Y/X_hat(T2)"),
        ("sup_mse_C_hybrid", "#1f77b4", "C: Hybrid (R_T2 + H_T2)"),
        ("sup_mse_HT2_pure", "#00008b", "Pure Refined H_T2"),
    ]):
        vals = [float(df_sup[df_sup["regime"] == reg][col_k].values[0]) for _, reg in r_grps]
        ax.bar(xs + (idx_k - 1.5) * bw, vals, width=bw, color=col, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in r_grps])
    ax.set_ylabel("Supervision Target Complex MSE vs. True H")
    ax.set_title("(d) Why C Wins at 5 dB: Target Variance Drops >5x", fontweight="bold")
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")

    plt.tight_layout()
    plt.savefig(fig_dir / "final_fig1_f1_feedback_mechanism.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig F2: Strict Zero-Confounder Task-Aligned Ablation
    # =========================================================================
    df_f2 = pd.read_csv(d_f2 / "f2_strict_results.csv")
    with open(d_f2 / "f2_causal_curves.json") as f:
        c_f2 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9))
    ax = axes[0]
    g2 = [("UMi\n10 dB", "uma_to_umi", 10.0), ("UMi\n15 dB", "uma_to_umi", 15.0), ("UMi\n20 dB", "uma_to_umi", 20.0), ("RT2\n15 dB", "rt4_to_rt2", 15.0), ("RT2\n20 dB", "rt4_to_rt2", 20.0)]
    x2 = np.arange(len(g2))
    bw2 = 0.16
    m2_spec = [
        ("Frozen", "#7f7f7f", "Frozen"),
        ("Aux_MaskSSL", "#d62728", "Aux (Random-2Sym SSL)"),
        ("Aux_SameInput", "#ff7f0e", "Aux (Identical [3,10] Input)"),
        ("Direct_Learning", "#1f77b4", "Direct (Shared Encoder)"),
        ("Unified_Learning", "#00008b", "Unified (Full Estimator)"),
    ]
    for idx_m, (md, col, lbl) in enumerate(m2_spec):
        ms, ss = [], []
        for _, sh, sv in g2:
            s = df_f2[(df_f2["shift"] == sh) & (df_f2["mode"] == md) & (df_f2["estimator"] == "T1") & (df_f2["snr_db"] == sv)]["complex_mse"]
            ms.append(float(s.mean())); ss.append(float(s.std(ddof=0)))
        ax.bar(x2 + (idx_m - 2.0) * bw2, ms, yerr=ss, width=bw2, color=col, capsize=2.0, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 4.5e-2)
    ax.set_xticks(x2)
    ax.set_xticklabels([g[0] for g in g2])
    ax.set_ylabel("Final Unseen Test T1 MSE (3 Indep. Repeats)")
    ax.set_title("(a) F2 Zero-Confounder Task-Aligned Ablation", fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2, loc="upper right")

    ax = axes[1]
    for md, col, ls, lbl in [
        ("Aux_MaskSSL", "#d62728", "--", "Aux (Random-2Sym SSL, Shared)"),
        ("Aux_SameInput", "#ff7f0e", "-.", "Aux (Identical [3,10] Input, Shared)"),
        ("Direct_Learning", "#1f77b4", "-", "Direct Learning (Shared Encoder)"),
        ("Unified_Learning", "#00008b", "-", "Unified Learning (Full Estimator)"),
    ]:
        y = mavg(c_f2["uma_to_umi"][md]["batch_mses_t1"], w=10)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(4.6e-3, 1.38e-2)
    ax.set_title("(b) Causal Online Convergence on UMa -> UMi (Zero Confounders)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    plt.savefig(fig_dir / "final_fig2_f2_strict_task_aligned.png", dpi=220)
    plt.close()

    # =========================================================================
    # Fig F3: Official TF Baselines + Strictly Independent 3-Repeat + LDPC BLER
    # =========================================================================
    df_tf = pd.read_csv(d_f3 / "f3_tf_official_mse.csv")
    df_pt = pd.read_csv(d_f3 / "f3_torch_indep_mse.csv")
    df_all = pd.concat([df_tf, df_pt], ignore_index=True)

    df_b_tf = pd.read_csv(d_f3 / "f3_tf_official_ber_bler.csv")
    df_b_pt = pd.read_csv(d_f3 / "f3_torch_indep_ber_bler.csv")
    df_ber = pd.concat([df_b_tf, df_b_pt], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))
    spec_f3 = [
        ("LS_Bilinear", "#bbbbbb", ":", "x", "LS"),
        ("DnCNN_Official_SelfSup_5Ep", "#e377c2", "--", "d", "DnCNN Official SelfSup (5Ep)"),
        ("HA03_LabelPilot_LS_5Ep", "#8c564b", "--", "v", "HA03 Official LabelPilot (+100%p)"),
        ("ChannelMAE_Official_TTT_1Ep", "#ffbb78", "--", "o", "ChannelMAE Official TTT (1Ep)"),
        ("ChannelMAE_Official_TTT_5Ep", "#ff7f0e", "-", "o", "ChannelMAE Official TTT (5Ep)"),
        ("PseudoLabel_Online", "#d62728", ":", "P", "Pseudo-Label Online"),
        ("ALMMSE_TargetOracle", "#666666", "--", "s", "ALMMSE (Target Oracle)"),
        ("Supervised_Online_Oracle", "#2ca02c", "-.", "^", "Supervised Oracle (T1)"),
        ("SoftEM_Classical", "#17becf", "--", "h", "SoftEM Classical (T2)"),
        ("Ours_T1_Online", "#1f77b4", "-", "*", "Ours-T1 Online (Pilot-Only)"),
        ("Ours_T2_Online", "#00008b", "-", "p", "Ours-T2 Online (Full, 2-Iter)"),
    ]
    for ax, (sh, title, ymin) in zip(axes[:2], [
        ("uma_to_umi", "(a) F3: UMa -> UMi Final Unseen Test (3 Indep.)", 1.2e-4),
        ("rt4_to_rt2", "(b) F3: RT4 -> RT2 Disjoint-CIR Test (3 Indep.)", 3.5e-5),
    ]):
        for m, col, ls, mk, lbl in spec_f3:
            sub = df_all[(df_all["shift"] == sh) & (df_all["method"] == m)]
            if len(sub) == 0:
                continue
            agg = sub.groupby("snr_db")["complex_mse"].mean().sort_index()
            ax.semilogy(agg.index, agg.values, color=col, linestyle=ls, marker=mk, label=lbl)
        ax.set_ylim(ymin, 1.4)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Test SNR (dB)")
        ax.set_ylabel("Complex MSE (NMSE)")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(fontsize=6.4, ncol=1, loc="lower left", framealpha=0.95)

    # (c) 5G LDPC (658/1024) Coded BLER on Final Unseen UMa -> UMi Test Set
    ax = axes[2]
    for m, col, ls, mk, lbl in [
        ("LS_Bilinear", "#999999", ":", "x", "LS"),
        ("DnCNN_Official_SelfSup_5Ep", "#e377c2", "--", "d", "DnCNN Official SelfSup"),
        ("HA03_LabelPilot_LS_5Ep", "#8c564b", "--", "v", "HA03 Official LabelPilot (+100%p)"),
        ("ChannelMAE_Official_TTT_1Ep", "#ffbb78", "--", "o", "ChannelMAE Official (1Ep)"),
        ("ChannelMAE_Official_TTT_5Ep", "#ff7f0e", "-", "o", "ChannelMAE Official (5Ep)"),
        ("ALMMSE_TargetOracle", "#555555", "--", "s", "ALMMSE Oracle"),
        ("Ours_T1_Online", "#1f77b4", "-", "*", "Ours-T1 Online"),
        ("Ours_T2_Online", "#00008b", "-", "p", "Ours-T2 Online"),
        ("Perfect_CSI", "#111111", "-.", "^", "Perfect CSI Bound"),
    ]:
        sub = df_ber[(df_ber["shift"] == "uma_to_umi") & (df_ber["method"] == m)].sort_values("snr_db")
        if len(sub) > 0:
            vals = np.maximum(sub["coded_bler"].values, 5e-4)
            ax.semilogy(sub["snr_db"], vals, color=col, linestyle=ls, marker=mk, label=lbl)
    ax.set_title("(c) F3: 5G LDPC Coded BLER (UMi Final Unseen)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Coded BLER (floor=5e-4, N=1000 blks/SNR)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(fontsize=7.2, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "final_fig3_f3_official_baselines_indep.png", dpi=220)
    plt.close()

    print(f"All 3 final F1-F3 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
