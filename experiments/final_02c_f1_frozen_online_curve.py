"""F1 Supplement: Frozen Baseline Online Per-Batch Causal MSE on UMa -> UMi (5 dB Stream, rep=0).

Strictly follows the exact inference conditions of `final_02_f1_feedback_mechanism.py` &
`run_online_fast_autogate()`:
  - Exact same UMa -> UMi 5 dB online stream (`data/umi_f3_online_5db_rep0.h5`, 4,000 frames)
  - Exact same `rep=0` offline initialization weights (`udd_v2_uma_to_umi_init0.pt`,
    `neural_em_uma_to_umi_init0.pt`)
  - ALL T1 and T2 parameters strictly FROZEN (forward inference only, zero updates)
  - Exact same `batch_size=32` (125 batches), `num_em_iters=2`, BF16 autocast, pilots
  - Verifies exact batch-0 parity (<1e-5) against existing A/B/C curves in `f1_causal_curves.json`
  - Directly reuses existing A, B, C online curves without retraining
  - Saves ONLY new non-overwriting files (never modifies existing F1 outputs or models).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import predict_track2_general
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.online_trainers import _pilot_mask_tensor
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2

BATCH_SIZE = 32
FIXED_EM_ITERS = 2
SMOOTH_WINDOW = 8


def mavg(x, w: int = SMOOTH_WINDOW) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


@torch.no_grad()
def run_frozen_online_inference(
    t1: UnifiedDDNetV2,
    t2: FullFrameNeuralEMNet,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    device: str = "cuda",
    use_bf16: bool = True,
) -> tuple[list[float], list[float]]:
    dev = torch.device(device)
    t1.eval()
    t2.eval()
    for p in list(t1.parameters()) + list(t2.parameters()):
        p.requires_grad = False

    p_dev = pilots.to(dev)
    use_amp = use_bf16 and dev.type == "cuda"
    mses_t1: list[float] = []
    mses_t2: list[float] = []

    for start in range(0, y_stream.shape[0], BATCH_SIZE):
        yb = y_stream[start : start + BATCH_SIZE].to(dev)
        hb = h_stream[start : start + BATCH_SIZE].to(dev)
        snrb = snr_stream[start : start + BATCH_SIZE].to(dev)
        bsz = yb.shape[0]
        nv = torch.pow(10.0, -snrb / 10.0)
        hp = extract_pilot_ls(yb, p_dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ho = torch.zeros_like(yb)
            ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            pm = _pilot_mask_tensor(bsz, dev)
            h_pre_t1 = t1(ho, pm, nv).to(torch.complex64)
            h_pre_t2 = predict_track2_general(
                t1, t2, yb, p_dev, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS, blind_snr=False
            ).to(torch.complex64)
            mses_t1.append(float(complex_mse_torch(hb, h_pre_t1).item()))
            mses_t2.append(float(complex_mse_torch(hb, h_pre_t2).item()))

    return mses_t1, mses_t2


def plot_t1_t2_side_by_side(
    frozen_t1: list[float],
    frozen_t2: list[float],
    curves_abc: dict,
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 2.0,
    })

    n_batches = len(frozen_t1)
    # Causal trailing-window x-axis in Received Frames: window ending at batch (i + w) -> (i + w) * 32 frames
    x_frames = (np.arange(n_batches - SMOOTH_WINDOW + 1) + SMOOTH_WINDOW) * BATCH_SIZE

    specs = [
        ("Frozen", frozen_t1, frozen_t2, "#6e6e6e", "--", 2.0, "Frozen (No Update)"),
        ("A_Independent", curves_abc["A_Independent"]["batch_mses_t1"], curves_abc["A_Independent"]["batch_mses_t2"], "#d62728", "-.", 1.9, "A. Independent (T1 -> R_T1)"),
        ("B_Symbol_Assisted", curves_abc["B_Symbol_Assisted"]["batch_mses_t1"], curves_abc["B_Symbol_Assisted"]["batch_mses_t2"], "#ff7f0e", ":", 2.2, "B. Symbol-Assisted (T2 -> R_T2)"),
        ("C_Refinement_Assisted", curves_abc["C_Refinement_Assisted"]["batch_mses_t1"], curves_abc["C_Refinement_Assisted"]["batch_mses_t2"], "#00008b", "-", 2.1, "C. Refinement-Assisted (T2 -> Hybrid)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9))

    # (a) Pilot-Based Estimation (T1)
    ax = axes[0]
    for _, y1, _, col, ls, lw, lbl in specs:
        ax.semilogy(x_frames, mavg(y1, SMOOTH_WINDOW), color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_title("(a) Pilot-Based Estimation (T1)", fontweight="bold")
    ax.set_xlabel("Received Frames")
    ax.set_ylabel("Causal MSE")
    ax.set_xlim(256, 4000)
    ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
    ax.set_ylim(1.45e-2, 4.15e-2)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])
    ax.legend(fontsize=8.4, loc="lower left", framealpha=0.95)

    # (b) Full-Frame Refinement (T2)
    ax = axes[1]
    for _, _, y2, col, ls, lw, lbl in specs:
        ax.semilogy(x_frames, mavg(y2, SMOOTH_WINDOW), color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_title("(b) Full-Frame Refinement (T2)", fontweight="bold")
    ax.set_xlabel("Received Frames")
    ax.set_ylabel("Causal MSE")
    ax.set_xlim(256, 4000)
    ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
    ax.set_ylim(6.7e-3, 1.40e-2)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013])
    ax.legend(fontsize=8.4, loc="lower left", framealpha=0.95)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--out-dir", type=str, default="runs/final_f1_feedback")
    parser.add_argument("--fig-path", type=str, default="reports/final_figures/final_fig1c_f1_umi5db_causal_t1_t2_with_frozen.png")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, cd, od = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    dev = torch.device(args.device)

    # Load existing A/B/C curves (READ-ONLY)
    with open(od / "f1_causal_curves.json") as f:
        curves_abc = json.load(f)["uma_to_umi_5db"]

    # Load exact pilots, rep=0 stream, and rep=0 init weights
    tr = load_dataset_h5(dd / "uma_offline_train.h5")
    pilots = torch.from_numpy(tr["pilots"]).to(dev)
    with h5py.File(dd / "umi_f3_online_5db_rep0.h5", "r") as hf:
        yo = torch.from_numpy(hf["y"][:])
        ho = torch.from_numpy(hf["h"][:])
        so = torch.from_numpy(hf["snr_db"][:])

    assert yo.shape[0] == 4000, f"Expected 4000 frames, got {yo.shape[0]}"

    t1 = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36).to(dev)
    t2 = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32).to(dev)
    t1.load_state_dict(torch.load(cd / "udd_v2_uma_to_umi_init0.pt", map_location=dev, weights_only=True))
    t2.load_state_dict(torch.load(cd / "neural_em_uma_to_umi_init0.pt", map_location=dev, weights_only=True))

    frozen_t1, frozen_t2 = run_frozen_online_inference(t1, t2, yo, ho, so, pilots, device=args.device, use_bf16=True)

    # Strict batch-0 parity verification against A, B, C!
    for gname in ("A_Independent", "B_Symbol_Assisted", "C_Refinement_Assisted"):
        d1 = abs(frozen_t1[0] - curves_abc[gname]["batch_mses_t1"][0])
        d2 = abs(frozen_t2[0] - curves_abc[gname]["batch_mses_t2"][0])
        assert d1 < 1e-5 and d2 < 1e-5, f"Batch-0 parity failed vs {gname}: dT1={d1}, dT2={d2}"
    print(f"[Parity Verified <1e-5] Batch-0 T1={frozen_t1[0]:.6f}, T2={frozen_t2[0]:.6f} matches A/B/C exactly!")

    # Save per-batch CSV (all 4 groups for convenient plotting/auditing, strictly new file!)
    per_batch_rows = []
    for i in range(len(frozen_t1)):
        per_batch_rows.append({
            "batch_idx": i,
            "received_frames": (i + 1) * BATCH_SIZE,
            "frozen_mse_t1": frozen_t1[i],
            "frozen_mse_t2": frozen_t2[i],
            "a_mse_t1": curves_abc["A_Independent"]["batch_mses_t1"][i],
            "a_mse_t2": curves_abc["A_Independent"]["batch_mses_t2"][i],
            "b_mse_t1": curves_abc["B_Symbol_Assisted"]["batch_mses_t1"][i],
            "b_mse_t2": curves_abc["B_Symbol_Assisted"]["batch_mses_t2"][i],
            "c_mse_t1": curves_abc["C_Refinement_Assisted"]["batch_mses_t1"][i],
            "c_mse_t2": curves_abc["C_Refinement_Assisted"]["batch_mses_t2"][i],
        })
    df_pb = pd.DataFrame(per_batch_rows)
    df_pb.to_csv(od / "f1_frozen_online_umi5db_per_batch.csv", index=False)

    # Save summary CSV
    summary_rows = []
    for gname, y1, y2 in [
        ("Frozen", frozen_t1, frozen_t2),
        ("A_Independent", curves_abc["A_Independent"]["batch_mses_t1"], curves_abc["A_Independent"]["batch_mses_t2"]),
        ("B_Symbol_Assisted", curves_abc["B_Symbol_Assisted"]["batch_mses_t1"], curves_abc["B_Symbol_Assisted"]["batch_mses_t2"]),
        ("C_Refinement_Assisted", curves_abc["C_Refinement_Assisted"]["batch_mses_t1"], curves_abc["C_Refinement_Assisted"]["batch_mses_t2"]),
    ]:
        a1, a2 = np.asarray(y1), np.asarray(y2)
        summary_rows.append({
            "regime": "uma_to_umi_5db",
            "rep": 0,
            "group": gname,
            "n_frames": len(a1) * BATCH_SIZE,
            "n_batches": len(a1),
            "mean_causal_mse_t1": float(a1.mean()),
            "std_batch_mse_t1": float(a1.std(ddof=0)),
            "final20_mse_t1": float(a1[-20:].mean()),
            "mean_causal_mse_t2": float(a2.mean()),
            "std_batch_mse_t2": float(a2.std(ddof=0)),
            "final20_mse_t2": float(a2[-20:].mean()),
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(od / "f1_frozen_online_umi5db_summary.csv", index=False)

    with open(od / "f1_frozen_online_umi5db_curve.json", "w") as f:
        json.dump(
            {
                "regime": "uma_to_umi_5db",
                "rep": 0,
                "batch_size": BATCH_SIZE,
                "num_em_iters": FIXED_EM_ITERS,
                "smooth_window": SMOOTH_WINDOW,
                "Frozen": {"batch_mses_t1": frozen_t1, "batch_mses_t2": frozen_t2},
            },
            f,
        )

    print("\n=== UMa -> UMi (5 dB Stream, rep=0, 4000 frames) Online Causal MSE Summary ===")
    print(df_sum.to_string(index=False))

    plot_t1_t2_side_by_side(frozen_t1, frozen_t2, curves_abc, Path(args.fig_path))
    print(f"\nSaved new data to {od}/f1_frozen_online_umi5db_* and figure to {args.fig_path}")


if __name__ == "__main__":
    main()
