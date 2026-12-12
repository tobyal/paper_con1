"""F1 Supplementary Experiment: T1 Continuous Channel MSE Diagnostic + Group D (Pure-Refinement).

Strictly reuses existing F1 results (`Frozen`, `A_Independent`, `B_Symbol_Assisted`,
`C_Refinement_Assisted`) without re-running them and without overwriting any existing
`f1_*.csv/json` files:

  1. Supplements `sup_mse_HT1_pure` (T1 continuous channel estimation MSE on the exact same
     data-symbol mask & rep=0 stream) using `measure_effective_supervision_quality()` from
     `final_02_f1_feedback_mechanism.py`, verifying parity with existing metrics and saving
     the merged diagnostic table to `runs/final_f1_feedback/f1_d_supervision_quality_with_ht1.csv`.
  2. Runs ONLY Group D (`D_Pure_Refinement`, `pure_refine_t1=True`, exact alpha=1.0 limit
     of hybrid supervision using ONLY T2's continuous refined channel H_T2 and ZERO R_T2
     decision-feedback loss) under the IDENTICAL F1 protocol:
       - Same 4 regimes (`uma_to_umi_10_15db`, `uma_to_umi_5db`, `rt4_to_rt2_10_15db`, `rt4_to_rt2_5db`)
       - Same 3 independent offline initializations (`init0`, `init1`, `init2`)
       - Same 3 independent online streams & seeds (`1000 + rep * 37`)
       - Same frozen T2 (`t2_policy="never"`), `conf_gate=0.0`, `online_em_iters=2`,
         `mask_strategy="fixed_pilot_snr"`, learning rate, noise injection, and update count
     Saves raw Group D outputs to NEW non-overwriting files:
       - `runs/final_f1_feedback/f1_d_eval_results.csv`
       - `runs/final_f1_feedback/f1_d_online_summary.csv`
       - `runs/final_f1_feedback/f1_d_causal_curves.json`
  3. Generates a non-overwriting comparison figure comparing Frozen/A/B/C/D and C vs D:
       - `reports/final_figures/final_fig1b_f1_pure_refinement_vs_hybrid.png`
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from channel_adapt.data_gen import load_dataset_h5
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2


def _import_final_02():
    p = Path(__file__).resolve().parent / "final_02_f1_feedback_mechanism.py"
    spec = importlib.util.spec_from_file_location("final_02_f1_feedback_mechanism", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mavg(x, w=8):
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def make_comparison_figure(
    df_eval_all: pd.DataFrame,
    df_sup_full: pd.DataFrame,
    curves_abc: Dict,
    curves_d: Dict,
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.9,
        "lines.markersize": 5.2,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))

    # (a) Causal Online T1 MSE on UMa -> UMi (5 dB Stream): A, B, C, D
    ax = axes[0, 0]
    for grp, src, col, ls, lbl in [
        ("A_Independent", curves_abc, "#d62728", "-.", "A. Independent (T1 -> R_T1)"),
        ("B_Symbol_Assisted", curves_abc, "#ff7f0e", "--", "B. Symbol-Assisted (T2 -> R_T2)"),
        ("C_Refinement_Assisted", curves_abc, "#1f77b4", "-", "C. Hybrid (R_T2 + H_T2, adaptive alpha)"),
        ("D_Pure_Refinement", curves_d, "#2ca02c", "-", "D. Pure-Refinement (H_T2 only, alpha=1)"),
    ]:
        y = mavg(src["uma_to_umi_5db"][grp]["batch_mses_t1"], w=8)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(1.65e-2, 4.3e-2)
    ax.set_title("(a) Causal Online T1 MSE on UMa -> UMi (5 dB Stream)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch, matched 85 updates)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.95)

    # (b) Causal Online T1 MSE on UMa -> UMi (10-15 dB Stream): C vs D
    ax = axes[0, 1]
    for grp, src, col, ls, lbl in [
        ("A_Independent", curves_abc, "#d62728", "-.", "A. Independent"),
        ("B_Symbol_Assisted", curves_abc, "#ff7f0e", "--", "B. Symbol-Assisted"),
        ("C_Refinement_Assisted", curves_abc, "#1f77b4", "-", "C. Hybrid (adaptive alpha)"),
        ("D_Pure_Refinement", curves_d, "#2ca02c", "-", "D. Pure-Refinement (alpha=1)"),
    ]:
        y = mavg(src["uma_to_umi_10_15db"][grp]["batch_mses_t1"], w=10)
        ax.semilogy(np.arange(len(y)), y, color=col, linestyle=ls, label=lbl)
    ax.set_title("(b) Causal Online T1 MSE on UMa -> UMi (10-15 dB Stream)", fontweight="bold")
    ax.set_xlabel("Online Batch Index (32 TTIs / batch, matched 147 updates)")
    ax.set_ylabel("Causal Pre-Update T1 Complex MSE")
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.95)

    # (c) Held-out T1 MSE at 15 dB & 20 dB across all 4 Regimes: Frozen, A, B, C, D
    ax = axes[1, 0]
    r_grps = [
        ("UMi\n10-15dB\n(15dB)", "uma_to_umi_10_15db", 15.0),
        ("UMi\n10-15dB\n(20dB)", "uma_to_umi_10_15db", 20.0),
        ("UMi\n5dB\n(15dB)", "uma_to_umi_5db", 15.0),
        ("RT2\n10-15dB\n(15dB)", "rt4_to_rt2_10_15db", 15.0),
        ("RT2\n10-15dB\n(20dB)", "rt4_to_rt2_10_15db", 20.0),
        ("RT2\n5dB\n(15dB)", "rt4_to_rt2_5db", 15.0),
    ]
    xr = np.arange(len(r_grps))
    bw = 0.16
    for idx_g, (g, col, lbl) in enumerate([
        ("Frozen", "#7f7f7f", "Frozen"),
        ("A_Independent", "#d62728", "A. Indep."),
        ("B_Symbol_Assisted", "#ff7f0e", "B. Symbol"),
        ("C_Refinement_Assisted", "#1f77b4", "C. Hybrid"),
        ("D_Pure_Refinement", "#2ca02c", "D. Pure (a=1)"),
    ]):
        ms, ss = [], []
        for _, reg, sv in r_grps:
            s = df_eval_all[
                (df_eval_all["regime"] == reg)
                & (df_eval_all["group"] == g)
                & (df_eval_all["estimator"] == "T1")
                & (df_eval_all["snr_db"] == sv)
            ]["complex_mse"]
            ms.append(float(s.mean()))
            ss.append(float(s.std(ddof=0)))
        ax.bar(xr + (idx_g - 2.0) * bw, ms, yerr=ss, width=bw, color=col, capsize=2.0, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 3.8e-2)
    ax.set_xticks(xr)
    ax.set_xticklabels([g[0] for g in r_grps], fontsize=8.3)
    ax.set_ylabel("Final Unseen Test T1 MSE (3 Indep. Repeats)")
    ax.set_title("(c) Cross-Regime T1 Test MSE: C (Hybrid) vs. D (Pure-Refinement)", fontweight="bold")
    ax.legend(fontsize=7.4, ncol=3, loc="upper left", framealpha=0.95)

    # (d) Supervision Target Quality Including T1 Continuous Channel H_T1
    ax = axes[1, 1]
    reg_list = [
        ("UMi\n10-15dB", "uma_to_umi_10_15db"),
        ("UMi\n5dB", "uma_to_umi_5db"),
        ("RT2\n10-15dB", "rt4_to_rt2_10_15db"),
        ("RT2\n5dB", "rt4_to_rt2_5db"),
    ]
    xs = np.arange(len(reg_list))
    bw_s = 0.16
    for idx_k, (col_k, col, lbl) in enumerate([
        ("sup_mse_A_RT1", "#d62728", "A: R_T1 = Y/X_hat(T1)"),
        ("sup_mse_B_RT2", "#ff7f0e", "B: R_T2 = Y/X_hat(T2)"),
        ("sup_mse_C_hybrid", "#1f77b4", "C: Hybrid (R_T2+H_T2)"),
        ("sup_mse_HT1_pure", "#9467bd", "T1 Continuous H_T1"),
        ("sup_mse_HT2_pure", "#2ca02c", "D: Pure T2 H_T2 (a=1)"),
    ]):
        vals = [float(df_sup_full[df_sup_full["regime"] == reg][col_k].values[0]) for _, reg in reg_list]
        ax.bar(xs + (idx_k - 2.0) * bw_s, vals, width=bw_s, color=col, label=lbl, edgecolor="black", linewidth=0.45)
    ax.set_yscale("log")
    ax.set_ylim(7e-4, 1.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in reg_list])
    ax.set_ylabel("Initial Target / Estimate MSE vs. True H (Data REs)")
    ax.set_title("(d) Supervision Quality Decomposition (Incl. T1 H_T1 & T2 H_T2)", fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--out-dir", type=str, default="runs/final_f1_feedback")
    parser.add_argument("--fig-path", type=str, default="reports/final_figures/final_fig1b_f1_pure_refinement_vs_hybrid.png")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    f02 = _import_final_02()
    dd, cd, od = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    dev = torch.device(args.device)

    # Load existing F1 outputs (READ-ONLY; NEVER overwritten!)
    df_existing_eval = pd.read_csv(od / "f1_eval_results.csv")
    df_existing_online = pd.read_csv(od / "f1_online_summary.csv")
    df_existing_sup = pd.read_csv(od / "f1_supervision_quality.csv")
    with open(od / "f1_causal_curves.json") as f:
        curves_existing = json.load(f)

    print("=" * 100)
    print("[F1 SUPPLEMENT] (1) T1 Continuous Channel MSE Diagnostic + (2) Group D: Pure-Refinement (alpha=1)")
    print("  Strictly reuses Frozen/A/B/C results | Same 3 offline inits x 3 online streams | T2 FROZEN | em=2")
    print("=" * 100)

    regimes = [
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_umi_10_15db", "umi_f3_online_rep{}.h5", "umi_f3_final_test.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_umi_5db", "umi_f3_online_5db_rep{}.h5", "umi_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_to_rt2_10_15db", "rt2_f3_online_rep{}.h5", "rt2_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_to_rt2_5db", "rt2_f3_online_5db_rep{}.h5", "rt2_f3_final_test.h5"),
    ]

    cfg_d = FastAutoGateConfig(
        sup_source="t2",
        pure_refine_t1=True,
        refine_tau=0.18,
        t2_policy="never",
        conf_gate=0.0,
        online_em_iters=f02.FIXED_EM_ITERS,
        mask_strategy="fixed_pilot_snr",
        device=args.device,
    )

    d_eval_rows, d_online_rows, sup_merged_rows = [], [], []
    d_curves: Dict[str, Dict] = {}

    for base_name, off_f, tag, on_tmpl, test_f in regimes:
        tr = load_dataset_h5(dd / off_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)
        off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))
        ev = f02.load_h5(dd / test_f)

        d_curves[tag] = {}
        d_agg = {"T1": [], "T2": [], "auc1": [], "auc2": [], "ser": []}

        for rep in range(3):
            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36).to(dev)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32).to(dev)
            t1_b.load_state_dict(torch.load(cd / f"udd_v2_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(cd / f"neural_em_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t1_b.eval()
            t2_b.eval()

            st = f02.load_h5(dd / on_tmpl.format(rep))
            yo, ho, xo, so = (
                torch.from_numpy(st["y"]),
                torch.from_numpy(st["h"]),
                torch.from_numpy(st["x"]),
                torch.from_numpy(st["snr_db"]),
            )

            # Task 1: Supplement T1 continuous channel estimation MSE on rep=0 & verify existing metrics match
            if rep == 0:
                diag = f02.measure_effective_supervision_quality(t1_b, t2_b, st, pilots, args.device)
                ex_row = df_existing_sup[df_existing_sup["regime"] == tag].iloc[0].to_dict()
                for k in ("ser_T1_pct", "ser_T2_pct", "sup_mse_A_RT1", "sup_mse_B_RT2", "sup_mse_HT2_pure", "sup_mse_C_hybrid"):
                    diff_k = abs(float(ex_row[k]) - float(diag[k]))
                    assert diff_k < 1e-5, f"Parity check failed for {tag}/{k}: existing={ex_row[k]} vs new={diag[k]}"
                # Reuse existing metrics verbatim + add new sup_mse_HT1_pure
                merged = {
                    "regime": tag,
                    "ser_T1_pct": float(ex_row["ser_T1_pct"]),
                    "ser_T2_pct": float(ex_row["ser_T2_pct"]),
                    "sup_mse_A_RT1": float(ex_row["sup_mse_A_RT1"]),
                    "sup_mse_B_RT2": float(ex_row["sup_mse_B_RT2"]),
                    "sup_mse_HT1_pure": float(diag["sup_mse_HT1_pure"]),
                    "sup_mse_HT2_pure": float(ex_row["sup_mse_HT2_pure"]),
                    "sup_mse_C_hybrid": float(ex_row["sup_mse_C_hybrid"]),
                }
                sup_merged_rows.append(merged)
                print(
                    f"\n>>> [F1-D {tag}] Supervision Quality (parity verified <1e-5): "
                    f"H_T1={merged['sup_mse_HT1_pure']:.5f} -> H_T2={merged['sup_mse_HT2_pure']:.5f} "
                    f"({merged['sup_mse_HT1_pure']/merged['sup_mse_HT2_pure']:.2f}x reduction) | "
                    f"A(R_T1)={merged['sup_mse_A_RT1']:.5f} | B(R_T2)={merged['sup_mse_B_RT2']:.5f} | "
                    f"C(Hybrid)={merged['sup_mse_C_hybrid']:.5f}"
                )

            # Task 2: Run Group D (Pure-Refinement, alpha=1) with IDENTICAL seed & protocol
            torch.manual_seed(1000 + rep * 37)
            np.random.seed(1000 + rep * 37)
            out = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg_d, x_stream=xo)

            # Verify exact same update count as Group C!
            c_upd = int(
                df_existing_online[
                    (df_existing_online["regime"] == tag)
                    & (df_existing_online["rep"] == rep)
                    & (df_existing_online["group"] == "C_Refinement_Assisted")
                ]["n_t1_upd"].iloc[0]
            )
            assert out["n_t1_upd"] == c_upd, f"Update count mismatch for {tag} rep={rep}: D={out['n_t1_upd']} vs C={c_upd}"

            m1, m2 = out["t1_model"], out["t2_model"]
            r1 = f02.eval_grid(lambda y, s: f02._pred_t1(m1, y, s, pilots), ev, args.device)
            r2 = f02.eval_grid(
                lambda y, s: predict_track2_general(m1, m2, y, pilots, 10 ** (-s / 10), qam_order=4, num_em_iters=f02.FIXED_EM_ITERS),
                ev,
                args.device,
            )

            auc1 = float(np.mean(out["batch_mses_t1"]))
            auc2 = float(np.mean(out["batch_mses_t2"]))
            ser_m = 100.0 * float(np.mean(out["batch_ser_sup"]))
            d_agg["T1"].append(r1)
            d_agg["T2"].append(r2)
            d_agg["auc1"].append(auc1)
            d_agg["auc2"].append(auc2)
            d_agg["ser"].append(ser_m)

            for trk, rdict in [("T1", r1), ("T2", r2)]:
                for snr, v in rdict.items():
                    d_eval_rows.append({"regime": tag, "rep": rep, "group": "D_Pure_Refinement", "estimator": trk, "snr_db": snr, "complex_mse": v})
            d_online_rows.append({
                "regime": tag,
                "rep": rep,
                "group": "D_Pure_Refinement",
                "n_t1_upd": out["n_t1_upd"],
                "n_conf_skip": out["n_conf_skip"],
                "online_auc_t1": auc1,
                "online_auc_t2": auc2,
                "online_final_t1": float(np.mean(out["batch_mses_t1"][-20:])),
                "online_final_t2": float(np.mean(out["batch_mses_t2"][-20:])),
                "mean_sup_ser_pct": ser_m,
                "adapt_sec": out["elapsed_sec"],
            })
            if rep == 0:
                d_curves[tag]["D_Pure_Refinement"] = {
                    "batch_mses_t1": out["batch_mses_t1"],
                    "batch_mses_t2": out["batch_mses_t2"],
                    "batch_ser_sup": out["batch_ser_sup"],
                }

        # Print direct comparison against existing C_Refinement_Assisted & Frozen
        for trk in ["T1", "T2"]:
            rl = d_agg[trk]
            parts = [f"{int(sv)}dB:{np.mean([d[sv] for d in rl]):.5f}±{np.std([d[sv] for d in rl]):.5f}" for sv in [0.0, 5.0, 10.0, 15.0, 20.0]]
            extra = f" | AUC1={np.mean(d_agg['auc1']):.5f}±{np.std(d_agg['auc1']):.5f} | AUC2={np.mean(d_agg['auc2']):.5f}" if trk == "T1" else ""
            print(f"  D_Pure_Refinement      [{trk}] -> " + " | ".join(parts) + extra)

            sub_c = df_existing_eval[(df_existing_eval["regime"] == tag) & (df_existing_eval["group"] == "C_Refinement_Assisted") & (df_existing_eval["estimator"] == trk)]
            c_parts = []
            for sv in [0.0, 5.0, 10.0, 15.0, 20.0]:
                cm = float(sub_c[sub_c["snr_db"] == sv]["complex_mse"].mean())
                dm = float(np.mean([d[sv] for d in rl]))
                pct = 100.0 * (dm - cm) / cm
                c_parts.append(f"{int(sv)}dB:{pct:+.2f}%")
            print(f"    Delta D vs C         [{trk}] -> " + " | ".join(c_parts))

    df_d_eval = pd.DataFrame(d_eval_rows)
    df_d_online = pd.DataFrame(d_online_rows)
    df_sup_merged = pd.DataFrame(sup_merged_rows)

    # Save ONLY to NEW files — never overwrite f1_eval_results.csv / f1_online_summary.csv / f1_supervision_quality.csv / f1_causal_curves.json!
    df_d_eval.to_csv(od / "f1_d_eval_results.csv", index=False)
    df_d_online.to_csv(od / "f1_d_online_summary.csv", index=False)
    df_sup_merged.to_csv(od / "f1_d_supervision_quality_with_ht1.csv", index=False)
    with open(od / "f1_d_causal_curves.json", "w") as f:
        json.dump(d_curves, f)

    df_eval_all = pd.concat([df_existing_eval, df_d_eval], ignore_index=True)
    make_comparison_figure(df_eval_all, df_sup_merged, curves_existing, d_curves, Path(args.fig_path))
    print(f"\nSaved Group D results to {od}/f1_d_* and figure to {args.fig_path} (existing F1 files untouched!).")


if __name__ == "__main__":
    main()
