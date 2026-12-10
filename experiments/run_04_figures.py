"""Generate publication-grade summary figures covering Exp 01 through Exp 06."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


def moving_avg(x, w=12):
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def main():
    repro_dir = Path("runs/exp01_reproduce")
    exp_dir = Path("runs/exp02_explore")
    stress_dir = Path("runs/exp03_stress")
    r2_dir = Path("runs/exp04_round2")
    r3_dir = Path("runs/exp06_round3")
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_rep = pd.read_csv(repro_dir / "reproduce_results.csv")
    df_exp = pd.read_csv(exp_dir / "explore_results.csv")
    df_r3 = pd.concat(
        [pd.read_csv(r3_dir / "round3_results_rt.csv"), pd.read_csv(r3_dir / "round3_results_3gpp.csv")],
        ignore_index=True,
    )
    df_ood = pd.read_csv(stress_dir / "ood_tdlc_results.csv")

    # ------------------------------------------------------------------
    # Fig 1: SNR vs Complex MSE (RT4->RT2, UMa->UMi, UMa->TDL-C)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))

    # Panel A & B: RT4->RT2 and UMa->UMi
    spec_ab = [
        ("LS", "rep", "#999999", ":", "x", "LS (Bilinear)"),
        ("ChannelMAE_Pretrained", "rep", "#d62728", "--", "v", "ChannelMAE Pretrained"),
        ("ChannelMAE_TTT_Official", "exp", "#ff7f0e", "-", "o", "ChannelMAE TTT (Baseline)"),
        ("ALMMSE_OracleSep", "rep", "#7f7f7f", "--", "s", "Oracle ALMMSE (Target Sep)"),
        ("JointOracleLMMSE", "rep", "#111111", "-.", "^", "Oracle Joint LMMSE (Pilot Ceiling)"),
        ("M11_OS_EB_LMMSE_EMBoot", "exp", "#8c564b", "--", "P", "T1: OS-EB-LMMSE (0.007ms/f)"),
        ("M05_UnifiedDDNet_N2N_Full", "exp", "#9467bd", "-", "D", "T1: UnifiedDDNet-v1 N2N"),
        ("R3_UnifiedDDV2_RobustGate", "r3", "#1f77b4", "-", "*", "T1: UnifiedDDNet-v2 Robust (Ours)"),
        ("R3_NeuralEM_1Iter_AdaptT1Only", "r3", "#2ca02c", "-", "h", "T2: NeuralEM-1Iter AdaptT1 (Ours)"),
        ("R3_NeuralEM_2Iter_RobustCoAdapt", "r3", "#00008b", "-", "p", "T2: NeuralEM-2Iter CoAdapt (Ours)"),
    ]
    for ax, (shift, title) in zip(
        axes[:2],
        [
            ("rt4_to_rt2", "Ray-Tracing: RT4 (City5) -> RT2 (City3)"),
            ("uma_to_umi", "3GPP Shift: UMa (5 m/s) -> UMi (30 m/s)"),
        ],
    ):
        for m, src, col, ls, mk, lbl in spec_ab:
            if src == "rep":
                sub = df_rep[(df_rep["shift"] == shift) & (df_rep["split"] == "online_eval") & (df_rep["method"] == m)]
            elif src == "exp":
                sub = df_exp[(df_exp["shift"] == shift) & (df_exp["method"] == m)]
            else:
                sub = df_r3[(df_r3["shift"] == shift) & (df_r3["method"] == m)]
            if len(sub) == 0:
                continue
            sub = sub.sort_values("snr_db")
            ax.semilogy(sub["snr_db"], sub["complex_mse"], color=col, linestyle=ls, marker=mk, label=lbl)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Test SNR (dB)")
        ax.set_ylabel("Channel Estimation Complex MSE (NMSE)")
        ax.set_xticks([0, 5, 10, 15, 20])

    # Panel C: Severe OOD UMa -> TDL-C (1000ns, 30 m/s)
    ax = axes[2]
    snrs = [0, 5, 10, 15, 20]
    ood_spec = [
        ("ChannelMAE_Pretrained", "#d62728", "--", "v", "ChannelMAE Pretrained"),
        ("ChannelMAE_TTT_Official", "#ff7f0e", "-", "o", "ChannelMAE TTT (Baseline)"),
        ("ALMMSE_OracleSep", "#7f7f7f", "--", "s", "Oracle ALMMSE"),
        ("JointOracleLMMSE", "#111111", "-.", "^", "Oracle Joint LMMSE"),
        ("UnifiedDDNet_N2N_Full", "#9467bd", "-", "D", "T1: UnifiedDDNet-v1 N2N"),
    ]
    for m, col, ls, mk, lbl in ood_spec:
        sub = df_ood[df_ood["method"] == m]
        if len(sub) > 0:
            vals = [float(sub[f"mse_{s}db"].values[0]) for s in snrs]
            ax.semilogy(snrs, vals, color=col, linestyle=ls, marker=mk, label=lbl)
    for m, col, ls, mk, lbl in [
        ("R3_UnifiedDDV2_RobustGate", "#1f77b4", "-", "*", "T1: UnifiedDDNet-v2 Robust (Ours)"),
        ("R3_NeuralEM_2Iter_RobustCoAdapt", "#00008b", "-", "p", "T2: NeuralEM-2Iter CoAdapt (Ours)"),
        ("R3_NeuralEM_LDPC_RobustCoAdapt", "#17becf", "-", "h", "T2: NeuralEM-LDPC Turbo (Ours)"),
    ]:
        sub = df_r3[(df_r3["shift"] == "uma_to_tdlc") & (df_r3["method"] == m)].sort_values("snr_db")
        if len(sub) > 0:
            ax.semilogy(sub["snr_db"], sub["complex_mse"], color=col, linestyle=ls, marker=mk, label=lbl)
    ax.set_title("Unseen OOD: UMa -> TDL-C (1000ns, 30 m/s)", fontweight="bold")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_xticks([0, 5, 10, 15, 20])

    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    axes[2].legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_main_snr_mse.png", dpi=220)
    plt.close()

    # ------------------------------------------------------------------
    # Fig 2: Causal Online Adaptation Dynamics (RT4->RT2 and UMa->UMi)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    for ax, (shift, title) in zip(
        axes,
        [
            ("rt4_to_rt2", "Causal Online Adaptation: RT4 -> RT2 (10-15 dB)"),
            ("uma_to_umi", "Causal Online Adaptation: UMa -> UMi (10-15 dB)"),
        ],
    ):
        with open(exp_dir / f"curves_{shift}.json") as f:
            c1 = json.load(f)
        with open(r2_dir / f"r2_curves_{shift}.json") as f:
            c2 = json.load(f)
        series = [
            (c1.get("ChannelMAE_TTT_Official"), "#ff7f0e", "-", "ChannelMAE TTT (Baseline)"),
            (c1.get("M11_OS_EB_LMMSE_EMBoot"), "#8c564b", "--", "T1: OS-EB-LMMSE (EMBoot)"),
            (c1.get("M05_UnifiedDDNet_N2N_Full"), "#9467bd", "-", "T1: UnifiedDDNet-v1 N2N"),
            (c2.get(f"{shift}_T1_UnifiedDDV2"), "#1f77b4", "-", "T1: UnifiedDDNet-v2 EM-Boot (Ours)"),
            (c2.get(f"{shift}_T2_NeuralEM"), "#00008b", "-", "T2: FullFrameNeuralEM (Ours)"),
        ]
        for arr, col, ls, lbl in series:
            if arr is not None:
                y = moving_avg(arr, w=12)
                ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
        ax.set_ylabel("Causal Pre-Update Complex MSE")
        ax.legend(fontsize=8.2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_online_adaptation_curves.png", dpi=220)
    plt.close()

    # ------------------------------------------------------------------
    # Fig 3: Continual Multi-City Shift (RT0 -> RT3 -> RT1 -> RT4 -> RT2)
    # ------------------------------------------------------------------
    with open(stress_dir / "continual_curves.json") as f:
        cc = json.load(f)
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    c_spec = [
        ("ChannelMAE_TTT", "#ff7f0e", "-", "ChannelMAE TTT (Baseline)"),
        ("OSEB_LMMSE_NoDrift", "#7f7f7f", "--", "T1: OS-EB-LMMSE (No Drift Detect)"),
        ("OSEB_LMMSE_DriftDetect", "#8c564b", "-", "T1: OS-EB-LMMSE + Pilot Drift Detect"),
        ("Hybrid_OSEB_DDRefiner", "#2ca02c", "-", "T1: Hybrid OS-EB + DD-Refiner"),
        ("UnifiedDDNet_N2N", "#1f77b4", "-", "T1: UnifiedDDNet-N2N (Ours)"),
        ("Track2_OS_SoftEM_Drift", "#00008b", "-", "T2: OS-SoftEM-Wiener + Drift Detect"),
    ]
    n_total = len(cc["ChannelMAE_TTT"])
    seg = n_total // 4
    for m, col, ls, lbl in c_spec:
        if m in cc:
            y = moving_avg(cc[m], w=10)
            ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ymin, ymax = ax.get_ylim()
    for k, cname in enumerate(["Shift 1: RT3 (City4)", "Shift 2: RT1 (City2)", "Shift 3: RT4 (City5)", "Shift 4: RT2 (City3)"]):
        ax.axvline(k * seg, color="black", linestyle=":", alpha=0.55)
        ax.text(k * seg + 6, ymax * 0.55, cname, fontsize=8.8, fontweight="bold")
    ax.set_title("Continual 4-City Online Adaptation (RT0 -> RT3 -> RT1 -> RT4 -> RT2, SNR = 15 dB)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch)")
    ax.set_ylabel("Causal Pre-Update Complex MSE")
    ax.legend(loc="lower left", fontsize=8.2, ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_continual_multicity.png", dpi=220)
    plt.close()

    # ------------------------------------------------------------------
    # Fig 4: Data Efficiency & Low-SNR Confidence-Gate Protection
    # ------------------------------------------------------------------
    df_eff = pd.read_csv(stress_dir / "data_efficiency.csv")
    df_low = pd.read_csv(stress_dir / "low_snr_stress.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))

    # Left: Online Data Efficiency (both RT2 and UMi at 15 dB)
    for shift, ls in [("rt4_to_rt2", "-"), ("uma_to_umi", "--")]:
        sub_e = df_eff[df_eff["shift"] == shift]
        tag = "RT2" if shift == "rt4_to_rt2" else "UMi"
        for m, col, mk in [
            ("ChannelMAE_TTT", "#ff7f0e", "o"),
            ("OS_EB_LMMSE", "#8c564b", "P"),
            ("UnifiedDDNet_N2N", "#1f77b4", "D"),
            ("Track2_OS_SoftEM", "#00008b", "h"),
        ]:
            s = sub_e[sub_e["method"] == m].sort_values("n_tti")
            axes[0].loglog(s["n_tti"], s["mse_15db"], color=col, linestyle=ls, marker=mk, label=f"{m} ({tag})")
    axes[0].set_title("Online Data Efficiency (Test SNR = 15 dB)", fontweight="bold")
    axes[0].set_xlabel("Number of Unlabeled Online TTIs")
    axes[0].set_ylabel("Held-Out Complex MSE (15 dB)")
    axes[0].legend(fontsize=7.2, ncol=2)

    # Right: 0 dB Online Stress Test (Before vs After Confidence Gate!)
    labels = ["RT4->RT2\n(0 dB Online)", "UMa->UMi\n(0 dB Online)"]
    x = np.arange(2)
    w = 0.18
    bars = [
        ("ChannelMAE (No Gate)", [
            float(df_low[(df_low["shift"] == "rt4_to_rt2") & (df_low["online_snr"] == "0db") & (df_low["method"] == "ChannelMAE_TTT_NoGate")]["mse_15db"].values[0]),
            float(df_low[(df_low["shift"] == "uma_to_umi") & (df_low["online_snr"] == "0db") & (df_low["method"] == "ChannelMAE_TTT_NoGate")]["mse_15db"].values[0]),
        ], "#ff7f0e"),
        ("UnifiedDD-v1 (Ungated)", [
            float(df_low[(df_low["shift"] == "rt4_to_rt2") & (df_low["online_snr"] == "0db") & (df_low["method"] == "UnifiedDDNet_N2N_Full")]["mse_15db"].values[0]),
            float(df_low[(df_low["shift"] == "uma_to_umi") & (df_low["online_snr"] == "0db") & (df_low["method"] == "UnifiedDDNet_N2N_Full")]["mse_15db"].values[0]),
        ], "#d62728"),
        ("T1: R3 UnifiedDDV2 (Conf-Gated)", [
            float(df_r3[(df_r3["shift"] == "rt2_low0db") & (df_r3["method"] == "R3_UnifiedDDV2_RobustGate") & (df_r3["snr_db"] == 15.0)]["complex_mse"].values[0]),
            float(df_r3[(df_r3["shift"] == "umi_low0db") & (df_r3["method"] == "R3_UnifiedDDV2_RobustGate") & (df_r3["snr_db"] == 15.0)]["complex_mse"].values[0]),
        ], "#1f77b4"),
        ("T2: R3 NeuralEM (Conf-Gated)", [
            float(df_r3[(df_r3["shift"] == "rt2_low0db") & (df_r3["method"] == "R3_NeuralEM_1Iter_AdaptT1Only") & (df_r3["snr_db"] == 15.0)]["complex_mse"].values[0]),
            float(df_r3[(df_r3["shift"] == "umi_low0db") & (df_r3["method"] == "R3_NeuralEM_2Iter_RobustCoAdapt") & (df_r3["snr_db"] == 15.0)]["complex_mse"].values[0]),
        ], "#00008b"),
    ]
    for i, (lbl, vals, col) in enumerate(bars):
        axes[1].bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Held-Out Complex MSE at Test SNR = 15 dB")
    axes[1].set_title("0 dB Online Stress Test: Effect of Automatic Confidence Gate", fontweight="bold")
    axes[1].legend(fontsize=8.0)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_efficiency_and_low_snr.png", dpi=220)
    plt.close()

    print(f"All 4 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
