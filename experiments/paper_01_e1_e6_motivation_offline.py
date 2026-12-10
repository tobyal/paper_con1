"""Paper Supplementary Experiments E1 (Motivation, Fig 6) & E6 (Offline Performance, Fig 13).

E1 — Motivation (Problem Verification):
  1. Compares pretrained estimators on Source Domain (RT4, UMa) vs Target Domain (RT2, UMi, TDL-C)
     to quantify performance degradation under dynamic wireless distribution shift.
  2. Quantifies the causal chain from channel estimation MSE -> recovered symbol SER ->
     raw self-supervised pseudo-channel error E[|R_raw - H|^2] (and excess error above AWGN floor sigma^2)
     -> 3-Sigma outlier-gated supervision error, comparing:
       - Pretrained ChannelMAE
       - Pretrained T1 (UnifiedDDNetV2, pilot-only)
       - Pretrained T2 (FullFrameNeuralEMNet, 1-iter & 2-iter full-frame refinement)

E6 — Offline Performance (Source-Domain Benchmark):
  Directly reuses the source-domain evaluation results (RT4 offline eval, UMa offline eval)
  comparing LS, ALMMSE (Source Oracle), JointOracleLMMSE (Source), ChannelMAE Pretrained,
  T1 (UnifiedDDNetV2), and T2 (FullFrameNeuralEMNet, fixed 1-iter & 2-iter).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import (
    apply_joint_lmmse_batched,
    apply_sequential_almmse,
    extract_pilot_ls,
    fit_oracle_joint_cov,
    fit_oracle_separable_cov,
    ls_bilinear_estimate,
)
from channel_adapt.data_gen import DATA_SYM_INDICES, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import predict_track2_general
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.neural_models import ChannelMAEReplica
from channel_adapt.online_trainers import _pilot_mask_tensor
from channel_adapt.qam_and_simo import qam_ser_torch, qam_soft_posterior
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2


@torch.no_grad()
def analyze_supervision_quality(
    predict_fn,
    data: Dict[str, np.ndarray],
    pilots: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 256,
) -> List[Dict]:
    """Measure channel MSE, data SER, raw & gated pseudo-channel MSE, and excess noise per SNR."""
    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    x_all = torch.from_numpy(data["x"])
    snr_all = data["snr_db"]

    data_mask = torch.zeros((14, 72), dtype=torch.bool, device=dev)
    for si in DATA_SYM_INDICES:
        data_mask[si, :] = True

    out_rows = []
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        nv_val = float(10.0 ** (-snr / 10.0))

        ch_mses, sers, raw_sup_mses, gated_sup_mses, inlier_fracs, mean_confs = [], [], [], [], [], []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb = y_all[bidx].to(dev)
            hb = h_all[bidx].to(dev)
            xb = x_all[bidx].to(dev)
            bsz = yb.shape[0]
            nv = torch.full((bsz,), nv_val, device=dev, dtype=torch.float32)

            h_hat = predict_fn(yb, float(snr)).to(torch.complex64)
            ch_mse = float(complex_mse_torch(hb, h_hat).item())

            x_bar, x_hard, _, conf = qam_soft_posterior(yb, h_hat, pilots, nv, qam_order=4)
            ser = qam_ser_torch(xb, x_hard, data_mask=data_mask)

            # Raw pseudo-channel R_raw = Y / x_hard on data REs
            r_raw = yb / x_hard
            dm_b = data_mask.unsqueeze(0).expand(bsz, -1, -1)
            diff_raw = (r_raw - hb).real.square() + (r_raw - hb).imag.square()
            raw_sup_mse = float(diff_raw[dm_b].mean().item())

            # 3-Sigma innovation outlier gate (exact FastAutoGate rule, strictly label-free!)
            innov_sq = (r_raw - h_hat).real.square() + (r_raw - h_hat).imag.square()
            inlier = (innov_sq <= (5.0 * nv_val + 0.08)) & dm_b
            inlier_frac = float(inlier.float().sum().item() / max(1.0, dm_b.float().sum().item()))
            if inlier.sum().item() > 0:
                gated_mse = float(diff_raw[inlier].mean().item())
            else:
                gated_mse = raw_sup_mse

            ch_mses.append(ch_mse)
            sers.append(ser)
            raw_sup_mses.append(raw_sup_mse)
            gated_sup_mses.append(gated_mse)
            inlier_fracs.append(inlier_frac)
            mean_confs.append(float(conf[dm_b].mean().item()))

        raw_m = float(np.mean(raw_sup_mses))
        gated_m = float(np.mean(gated_sup_mses))
        out_rows.append({
            "snr_db": float(snr),
            "awgn_floor": nv_val,
            "ch_mse": float(np.mean(ch_mses)),
            "data_ser": float(np.mean(sers)),
            "raw_sup_mse": raw_m,
            "raw_excess_mse": raw_m - nv_val,
            "gated_sup_mse": gated_m,
            "gated_excess_mse": gated_m - nv_val,
            "inlier_frac": float(np.mean(inlier_fracs)),
            "mean_conf": float(np.mean(mean_confs)),
        })
    return out_rows


@torch.no_grad()
def eval_ch_mse_only(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    snr_all = data["snr_db"]
    res = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb, hb = y_all[bidx].to(dev), h_all[bidx].to(dev)
            mses.append(float(complex_mse_torch(hb, predict_fn(yb, float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/paper_e1_e6")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, repd, r2d, od = Path(args.data_dir), Path(args.repro_dir), Path(args.r2_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    e6_rows = []
    e1_shift_rows = []
    e1_sup_rows = []

    def _pred_t1(m, y, s, pilots):
        hp = extract_pilot_ls(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))

    print("=" * 98)
    print("[E1 & E6] Offline Source Performance + Domain Shift Degradation + Supervision Quality Analysis")
    print("=" * 98)

    scenarios = [
        ("rt4_to_rt2", "RT4", "rt4_offline_train.h5", "rt4_offline_eval.h5", [("RT2", "rt2_eval.h5")]),
        ("uma_to_umi", "UMa", "uma_offline_train.h5", "uma_offline_eval.h5", [("UMi", "umi_eval.h5"), ("TDL-C", "tdlc_eval.h5")]),
    ]

    for base_name, src_label, tr_f, src_ev_f, tgt_list in scenarios:
        tr = load_dataset_h5(dd / tr_f)
        src_ev = load_dataset_h5(dd / src_ev_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)

        # Fit Source-Domain Oracle LMMSE (for E6 offline comparison!)
        h_tr_t = torch.from_numpy(tr["h"][:8000]).to(dev)
        rf_src, rt_src = fit_oracle_separable_cov(h_tr_t)
        rhp_src, rpp_src = fit_oracle_joint_cov(h_tr_t)

        cmae = ChannelMAEReplica()
        cmae.load_state_dict(torch.load(repd / "checkpoints" / f"channelmae_{base_name}.pt", map_location=dev, weights_only=True))
        cmae.to(dev).eval()

        t1 = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
        t2 = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
        t1.load_state_dict(torch.load(r2d / "checkpoints" / f"udd_v2_{base_name}.pt", map_location=dev, weights_only=True))
        t2.load_state_dict(torch.load(r2d / "checkpoints" / f"neural_em_{base_name}.pt", map_location=dev, weights_only=True))
        t1.to(dev).eval()
        t2.to(dev).eval()

        # --- E6: Offline Source Performance ---
        offline_methods = [
            ("LS_Bilinear", "Track1", lambda y, s: ls_bilinear_estimate(y, pilots)),
            ("ALMMSE_SourceOracle", "Oracle", lambda y, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), rf_src, rt_src, 10**(-s/10))),
            ("JointLMMSE_SourceOracle", "Oracle", lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), rhp_src, rpp_src, 10**(-s/10))),
            ("ChannelMAE_Pretrained", "Track1", lambda y, s: cmae.main_branch(extract_pilot_ls(y, pilots))),
            ("Ours_T1_Pretrained", "Track1", lambda y, s: _pred_t1(t1, y, s, pilots)),
            ("Ours_T2_Pretrained_1Iter", "Track2", lambda y, s: predict_track2_general(t1, t2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=1)),
            ("Ours_T2_Pretrained_2Iter", "Track2", lambda y, s: predict_track2_general(t1, t2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=2)),
        ]
        print(f"\n--- [E6] Offline Source Domain: {src_label} ({base_name}) ---")
        for mname, trk, fn in offline_methods:
            res = eval_ch_mse_only(fn, src_ev, args.device)
            for snr, cmse in res.items():
                e6_rows.append({"base": base_name, "domain": src_label, "method": mname, "track": trk, "snr_db": snr, "complex_mse": cmse})
            s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())])
            print(f"  [E6 {src_label:<4} | {trk:<6}] {mname:<25} -> {s_str}")

        # --- E1: Source vs Target Degradation & Self-Supervision Quality ---
        sup_models = [
            ("ChannelMAE_Pretrained", lambda y, s: cmae.main_branch(extract_pilot_ls(y, pilots))),
            ("Ours_T1_Pretrained", lambda y, s: _pred_t1(t1, y, s, pilots)),
            ("Ours_T2_Pretrained_1Iter", lambda y, s: predict_track2_general(t1, t2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=1)),
            ("Ours_T2_Pretrained_2Iter", lambda y, s: predict_track2_general(t1, t2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=2)),
        ]

        # Evaluate on Source AND each Target eval set
        eval_domains = [(src_label, "source", src_ev)] + [(tl, "target", load_dataset_h5(dd / tf)) for tl, tf in tgt_list]
        for dom_label, dom_role, ev_data in eval_domains:
            print(f"\n--- [E1] Supervision Quality Analysis: {base_name} -> {dom_label} ({dom_role}) ---")
            for mname, fn in sup_models:
                q_rows = analyze_supervision_quality(fn, ev_data, pilots, args.device)
                for r in q_rows:
                    row_full = {"base": base_name, "domain": dom_label, "role": dom_role, "method": mname, **r}
                    e1_sup_rows.append(row_full)
                    e1_shift_rows.append({"base": base_name, "domain": dom_label, "role": dom_role, "method": mname, "snr_db": r["snr_db"], "complex_mse": r["ch_mse"]})
                # Print compact summary at 10 dB and 15 dB (typical online stream SNRs!)
                r10 = [r for r in q_rows if r["snr_db"] == 10.0][0]
                r15 = [r for r in q_rows if r["snr_db"] == 15.0][0]
                print(
                    f"  [{dom_label:<5}] {mname:<25} | "
                    f"10dB: MSE={r10['ch_mse']:.5f}, SER={r10['data_ser']*100:5.2f}%, RawEx={r10['raw_excess_mse']:.5f}, GateEx={r10['gated_excess_mse']:.5f} | "
                    f"15dB: MSE={r15['ch_mse']:.5f}, SER={r15['data_ser']*100:5.2f}%, RawEx={r15['raw_excess_mse']:.5f}, GateEx={r15['gated_excess_mse']:.5f}"
                )

    pd.DataFrame(e6_rows).to_csv(od / "e6_offline_performance.csv", index=False)
    pd.DataFrame(e1_shift_rows).to_csv(od / "e1_domain_shift.csv", index=False)
    pd.DataFrame(e1_sup_rows).to_csv(od / "e1_supervision_quality.csv", index=False)
    print(f"\nSaved E1 & E6 results to {od}")


if __name__ == "__main__":
    main()
