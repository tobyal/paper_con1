"""Experiment 03: Continual Multi-City Shifts, Low-SNR Stress (0/5 dB), OOD TDL-C, & Data Efficiency.

Tests all core open-ended criteria from the task specification:
  1. Continual adaptation across 4 sequential city shifts (RT0 -> RT3 -> RT1 -> RT4 -> RT2, SNR 15 dB)
     including ablation of our pilot-only distribution-shift detector!
  2. Low-SNR online adaptation stress test (0 dB and 5 dB online streams on RT2 and UMi),
     where ChannelMAE's uncoded TTT degrades below the pretrained baseline!
  3. Unseen OOD channel family shift (UMa 5 m/s -> TDL-C 1000ns 30 m/s).
  4. Online data-efficiency curve (32, 128, 512, 2048, 10000 TTIs).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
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
)
from channel_adapt.data_gen import PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.metrics import complex_mse_torch, summarize_online_curve
from channel_adapt.neural_models import ChannelMAEReplica, HybridDelayDopplerRefiner, UnifiedDelayDopplerNet
from channel_adapt.online_lmmse import OnlineLMMSEConfig, OnlineSelfSupervisedLMMSE
from channel_adapt.online_trainers import (
    _pilot_mask_tensor,
    pretrain_channelmae,
    pretrain_unified_net,
    run_online_channelmae,
    run_online_hybrid_lmmse_neural,
    run_online_lmmse_system,
    run_online_unified_n2n,
)
from channel_adapt.semiblind_em import OnlineSoftEMEstimator


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    snr_all = data["snr_db"]
    res: Dict[float, float] = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb = y_all[bidx].to(dev)
            hb = h_all[bidx].to(dev)
            mses.append(float(complex_mse_torch(hb, predict_fn(yb, float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def run_continual_experiment(data_dir: Path, out_dir: Path, device: str):
    print(f"\n{'=' * 90}\n[EXP03-A] Continual Multi-City Shift: RT0 -> RT3 -> RT1 -> RT4 -> RT2 (15 dB)\n{'=' * 90}")
    tr0 = load_dataset_h5(data_dir / "rt0_offline_train.h5")
    cont = load_dataset_h5(data_dir / "continual_rt_stream.h5")
    pilots = torch.from_numpy(tr0["pilots"]).to(device)

    n_val = tr0["h"].shape[0] // 10
    h_tr = torch.from_numpy(tr0["h"][n_val:])
    y_tr = torch.from_numpy(tr0["y"][n_val:])
    x_tr = torch.from_numpy(tr0["x"][n_val:])
    snr_tr = torch.from_numpy(tr0["snr_db"][n_val:])
    h_val = torch.from_numpy(tr0["h"][:n_val])
    y_val = torch.from_numpy(tr0["y"][:n_val])
    snr_val = torch.from_numpy(tr0["snr_db"][:n_val])

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pretrain ChannelMAE & UnifiedDDNet on RT0
    cmae_p = ckpt_dir / "channelmae_rt0.pt"
    cmae = ChannelMAEReplica()
    if cmae_p.exists():
        cmae.load_state_dict(torch.load(cmae_p, map_location=device, weights_only=True))
    else:
        pretrain_channelmae(cmae, h_tr, y_tr, x_tr, pilots, h_val, y_val, epochs=60, device=device)
        torch.save(cmae.state_dict(), cmae_p)

    udd_p = ckpt_dir / "unified_ddnet_rt0.pt"
    udd = UnifiedDelayDopplerNet(channels=32, num_blocks=5, snr_dim=32)
    if udd_p.exists():
        udd.load_state_dict(torch.load(udd_p, map_location=device, weights_only=True))
    else:
        pretrain_unified_net(udd, h_tr, y_tr, x_tr, snr_tr, pilots, h_val, y_val, snr_val, epochs=50, device=device)
        torch.save(udd.state_dict(), udd_p)

    y_st = torch.from_numpy(cont["y"])
    h_st = torch.from_numpy(cont["h"])
    x_st = torch.from_numpy(cont["x"])
    s_st = torch.from_numpy(cont["snr_db"])

    curves = {}
    out_cmae = run_online_channelmae(cmae, y_st, h_st, x_st, s_st, pilots, batch_size=32, lr=5e-4, device=device)
    curves["ChannelMAE_TTT"] = out_cmae["batch_mses"]

    out_udd = run_online_unified_n2n(
        udd, y_st, h_st, x_st, s_st, pilots, batch_size=32, lr=5e-4, replay_capacity=128, replay_batch=32, ema_decay=0.92, device=device
    )
    curves["UnifiedDDNet_N2N"] = out_udd["batch_mses"]

    # OS-EB-LMMSE without drift detect (slow forgetting)
    ol_nodrift = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.995, drift_detect=False, device=device)
    )
    ol_nodrift.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
    out_nd = run_online_lmmse_system(ol_nodrift, y_st, h_st, x_st, s_st, pilots, batch_size=32)
    curves["OSEB_LMMSE_NoDrift"] = out_nd["batch_mses"]

    # OS-EB-LMMSE WITH pilot-only drift detector + Track 2 Soft-EM!
    ol_drift = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(
            mode="shrink_joint", recovery="soft_em", forgetting=0.985,
            drift_detect=True, drift_thresh=0.30, drift_forgetting=0.65, device=device
        )
    )
    ol_drift.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
    em_drift = OnlineSoftEMEstimator(ol_drift, num_em_iters=3, num_cg_iters=12)
    out_dr = run_online_lmmse_system(
        ol_drift, y_st, h_st, x_st, s_st, pilots, batch_size=32, track2_em=em_drift, bootstrap_with_em=True
    )
    curves["OSEB_LMMSE_DriftDetect"] = out_dr["batch_mses"]
    curves["Track2_OS_SoftEM_Drift"] = out_dr["batch_mses_t2"]

    # Hybrid OS-EB-LMMSE + DDRefiner with drift detector
    ol_hyb = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(
            mode="shrink_joint", recovery="soft_em", forgetting=0.985,
            drift_detect=True, drift_thresh=0.30, drift_forgetting=0.65, device=device
        )
    )
    ol_hyb.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
    em_hyb = OnlineSoftEMEstimator(ol_hyb, num_em_iters=2, num_cg_iters=10)
    ref_c = HybridDelayDopplerRefiner(channels=24, num_blocks=4, snr_dim=24)
    out_hyb = run_online_hybrid_lmmse_neural(
        ol_hyb, ref_c, y_st, h_st, x_st, s_st, pilots,
        batch_size=32, lr=5e-4, replay_capacity=128, replay_batch=32, ema_decay=0.92, bootstrap_em=em_hyb, device=device
    )
    curves["Hybrid_OSEB_DDRefiner"] = out_hyb["batch_mses"]

    # Summarize per-city segment (each city = 5000 frames = ~156 batches)
    rows = []
    cities = ["RT3_City4", "RT1_City2", "RT4_City5", "RT2_City3"]
    seg_len = len(curves["ChannelMAE_TTT"]) // 4
    for m_name, c_vals in curves.items():
        arr = np.asarray(c_vals)
        row = {"method": m_name, "overall_mean_mse": float(arr.mean())}
        for ci, cname in enumerate(cities):
            seg = arr[ci * seg_len : (ci + 1) * seg_len]
            row[f"{cname}_mean"] = float(seg.mean())
            row[f"{cname}_last30"] = float(seg[-30:].mean())
        rows.append(row)
        print(
            f"  {m_name:<26} | Overall={row['overall_mean_mse']:.5f} | "
            + " | ".join([f"{c}:{row[f'{c}_mean']:.5f}(tail:{row[f'{c}_last30']:.5f})" for c in cities])
        )
    print(f"  Drift events triggered by pilot-only detector: {ol_drift.drift_events}")

    with open(out_dir / "continual_curves.json", "w") as f:
        json.dump(curves, f)
    pd.DataFrame(rows).to_csv(out_dir / "continual_summary.csv", index=False)


def run_low_snr_and_ood_and_efficiency(data_dir: Path, repro_dir: Path, explore_dir: Path, out_dir: Path, device: str):
    # --- B. Low-SNR Online Adaptation Stress (0 dB and 5 dB on RT2 and UMi) ---
    print(f"\n{'=' * 90}\n[EXP03-B] Low-SNR Online Adaptation Stress Test (0 dB & 5 dB streams)\n{'=' * 90}")
    low_rows = []
    for shift, off_f, ev_f, low_snrs in [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt2_eval.h5", [("0db", "rt2_online_0db.h5"), ("5db", "rt2_online_5db.h5")]),
        ("uma_to_umi", "uma_offline_train.h5", "umi_eval.h5", [("0db", "umi_online_0db.h5"), ("5db", "umi_online_5db.h5")]),
    ]:
        tr = load_dataset_h5(data_dir / off_f)
        ev = load_dataset_h5(data_dir / ev_f)
        pilots = torch.from_numpy(tr["pilots"]).to(device)
        h_tr = torch.from_numpy(tr["h"][:4000])

        cmae = ChannelMAEReplica()
        cmae.load_state_dict(torch.load(repro_dir / "checkpoints" / f"channelmae_{shift}.pt", map_location=device, weights_only=True))
        cmae.to(device).eval()

        udd = UnifiedDelayDopplerNet(channels=32, num_blocks=5, snr_dim=32)
        udd.load_state_dict(torch.load(explore_dir / "checkpoints" / f"unified_ddnet_{shift}.pt", map_location=device, weights_only=True))
        udd.to(device).eval()

        for snr_tag, st_file in low_snrs:
            st = load_dataset_h5(data_dir / st_file)
            y_st = torch.from_numpy(st["y"])
            h_st = torch.from_numpy(st["h"])
            x_st = torch.from_numpy(st["x"])
            s_st = torch.from_numpy(st["snr_db"])

            # 1. ChannelMAE (forced without 5dB gate, showing Fig. 11 breakdown)
            o_cm = run_online_channelmae(cmae, y_st, h_st, x_st, s_st, pilots, snr_gate_db=-10.0, device=device)
            res_cm = eval_grid(lambda y, s: o_cm["model"].main_branch(extract_pilot_ls(y, pilots)), ev, device)

            # 2. UnifiedDDNet_N2N_Full (confidence-weighted + replay, NO hard gate!)
            o_ud = run_online_unified_n2n(udd, y_st, h_st, x_st, s_st, pilots, device=device)
            def _pred_u(y, s):
                hp = extract_pilot_ls(y, pilots)
                h_obs = torch.zeros_like(y)
                h_obs[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
                h_obs[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
                return o_ud["model"](h_obs, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))
            res_ud = eval_grid(_pred_u, ev, device)

            # 3. OS-EB-LMMSE (EM-bootstrapped)
            ol = OnlineSelfSupervisedLMMSE(OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, device=device))
            ol.warm_start_from_offline(h_tr, prior_weight=32.0)
            em_b = OnlineSoftEMEstimator(ol, num_em_iters=2, num_cg_iters=10)
            run_online_lmmse_system(ol, y_st, h_st, x_st, s_st, pilots, track2_em=em_b, bootstrap_with_em=True)
            res_ol = eval_grid(lambda y, s: ol.predict_pilot_only(y, pilots, 10.0 ** (-s / 10.0)), ev, device)

            # 4. Track 2 Soft-EM Wiener
            em_t2 = OnlineSoftEMEstimator(ol, num_em_iters=3, num_cg_iters=12)
            res_em = eval_grid(lambda y, s: em_t2.predict(y, pilots, 10.0 ** (-s / 10.0)), ev, device)

            for m_name, res in [
                ("ChannelMAE_TTT_NoGate", res_cm),
                ("UnifiedDDNet_N2N_Full", res_ud),
                ("OS_EB_LMMSE_EMBoot", res_ol),
                ("Track2_OS_SoftEM_Wiener", res_em),
            ]:
                low_rows.append(
                    {
                        "shift": shift,
                        "online_snr": snr_tag,
                        "method": m_name,
                        **{f"mse_{int(k)}db": v for k, v in res.items()},
                        "mse_avg": float(np.mean(list(res.values()))),
                    }
                )
                print(
                    f"  [{shift} | online={snr_tag}] {m_name:<25} -> "
                    + " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())])
                )
    pd.DataFrame(low_rows).to_csv(out_dir / "low_snr_stress.csv", index=False)

    # --- C. Severe Unseen OOD Shift: UMa 5 m/s -> TDL-C 1000ns 30 m/s ---
    print(f"\n{'=' * 90}\n[EXP03-C] Severe Unseen OOD Shift: UMa (5 m/s) -> TDL-C (1000ns, 30 m/s)\n{'=' * 90}")
    tr_u = load_dataset_h5(data_dir / "uma_offline_train.h5")
    tdl_on = load_dataset_h5(data_dir / "tdlc_online.h5")
    tdl_ev = load_dataset_h5(data_dir / "tdlc_eval.h5")
    pilots = torch.from_numpy(tr_u["pilots"]).to(device)
    y_st = torch.from_numpy(tdl_on["y"])
    h_st = torch.from_numpy(tdl_on["h"])
    x_st = torch.from_numpy(tdl_on["x"])
    s_st = torch.from_numpy(tdl_on["snr_db"])

    r_f_tdl, r_t_tdl = fit_oracle_separable_cov(h_st.to(device))
    r_hp_tdl, r_pp_tdl = fit_oracle_joint_cov(h_st.to(device))

    cmae_u = ChannelMAEReplica()
    cmae_u.load_state_dict(torch.load(repro_dir / "checkpoints" / "channelmae_uma_to_umi.pt", map_location=device, weights_only=True))
    cmae_u.to(device).eval()

    udd_u = UnifiedDelayDopplerNet(channels=32, num_blocks=5, snr_dim=32)
    udd_u.load_state_dict(torch.load(explore_dir / "checkpoints" / "unified_ddnet_uma_to_umi.pt", map_location=device, weights_only=True))
    udd_u.to(device).eval()

    ood_rows = []
    def log_ood(m_name, res):
        ood_rows.append({"method": m_name, **{f"mse_{int(k)}db": v for k, v in res.items()}, "mse_avg": float(np.mean(list(res.values())))})
        print(f"  [TDL-C OOD] {m_name:<28} -> " + " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())]))

    log_ood("ALMMSE_OracleSep", eval_grid(lambda y, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), r_f_tdl, r_t_tdl, 10**(-s/10)), tdl_ev, device))
    log_ood("JointOracleLMMSE", eval_grid(lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), r_hp_tdl, r_pp_tdl, 10**(-s/10)), tdl_ev, device))
    log_ood("ChannelMAE_Pretrained", eval_grid(lambda y, s: cmae_u.main_branch(extract_pilot_ls(y, pilots)), tdl_ev, device))

    o_cm_t = run_online_channelmae(cmae_u, y_st, h_st, x_st, s_st, pilots, device=device)
    log_ood("ChannelMAE_TTT_Official", eval_grid(lambda y, s: o_cm_t["model"].main_branch(extract_pilot_ls(y, pilots)), tdl_ev, device))

    o_ud_t = run_online_unified_n2n(udd_u, y_st, h_st, x_st, s_st, pilots, device=device)
    log_ood(
        "UnifiedDDNet_N2N_Full",
        eval_grid(
            lambda y, s: o_ud_t["model"](
                torch.zeros_like(y).scatter(1, torch.tensor(PILOT_SYM_INDICES, device=y.device).view(1, 2, 1).expand(y.shape[0], 2, 72), extract_pilot_ls(y, pilots)),
                _pilot_mask_tensor(y.shape[0], y.device),
                10**(-s/10),
            ),
            tdl_ev,
            device,
        ),
    )

    ol_t = OnlineSelfSupervisedLMMSE(OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.995, device=device))
    ol_t.warm_start_from_offline(torch.from_numpy(tr_u["h"][:4000]), prior_weight=32.0)
    em_tb = OnlineSoftEMEstimator(ol_t, num_em_iters=2, num_cg_iters=10)
    run_online_lmmse_system(ol_t, y_st, h_st, x_st, s_st, pilots, track2_em=em_tb, bootstrap_with_em=True)
    log_ood("OS_EB_LMMSE_EMBoot", eval_grid(lambda y, s: ol_t.predict_pilot_only(y, pilots, 10**(-s/10)), tdl_ev, device))

    em_t2 = OnlineSoftEMEstimator(ol_t, num_em_iters=3, num_cg_iters=12)
    log_ood("Track2_OS_SoftEM_Wiener", eval_grid(lambda y, s: em_t2.predict(y, pilots, 10**(-s/10)), tdl_ev, device))
    pd.DataFrame(ood_rows).to_csv(out_dir / "ood_tdlc_results.csv", index=False)

    # --- D. Online Data Efficiency Sweep (32, 128, 512, 2048, 10000 TTIs on RT2 & UMi) ---
    print(f"\n{'=' * 90}\n[EXP03-D] Online Data Efficiency Sweep (32 .. 10000 TTIs)\n{'=' * 90}")
    eff_rows = []
    budgets = [32, 128, 512, 2048, 10000]
    for shift, off_f, on_f, ev_f in [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt2_online.h5", "rt2_eval.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "umi_online.h5", "umi_eval.h5"),
    ]:
        tr = load_dataset_h5(data_dir / off_f)
        on = load_dataset_h5(data_dir / on_f)
        ev = load_dataset_h5(data_dir / ev_f)
        pilots = torch.from_numpy(tr["pilots"]).to(device)
        h_tr = torch.from_numpy(tr["h"][:4000])

        cmae = ChannelMAEReplica()
        cmae.load_state_dict(torch.load(repro_dir / "checkpoints" / f"channelmae_{shift}.pt", map_location=device, weights_only=True))
        cmae.to(device).eval()

        udd = UnifiedDelayDopplerNet(channels=32, num_blocks=5, snr_dim=32)
        udd.load_state_dict(torch.load(explore_dir / "checkpoints" / f"unified_ddnet_{shift}.pt", map_location=device, weights_only=True))
        udd.to(device).eval()

        for n_tti in budgets:
            y_b = torch.from_numpy(on["y"][:n_tti])
            h_b = torch.from_numpy(on["h"][:n_tti])
            x_b = torch.from_numpy(on["x"][:n_tti])
            s_b = torch.from_numpy(on["snr_db"][:n_tti])

            o_cm = run_online_channelmae(cmae, y_b, h_b, x_b, s_b, pilots, device=device)
            r_cm = eval_grid(lambda y, s: o_cm["model"].main_branch(extract_pilot_ls(y, pilots)), ev, device)

            o_ud = run_online_unified_n2n(udd, y_b, h_b, x_b, s_b, pilots, device=device)
            r_ud = eval_grid(
                lambda y, s: o_ud["model"](
                    torch.zeros_like(y).scatter(1, torch.tensor(PILOT_SYM_INDICES, device=y.device).view(1, 2, 1).expand(y.shape[0], 2, 72), extract_pilot_ls(y, pilots)),
                    _pilot_mask_tensor(y.shape[0], y.device),
                    10**(-s/10),
                ),
                ev,
                device,
            )

            ol = OnlineSelfSupervisedLMMSE(OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, device=device))
            ol.warm_start_from_offline(h_tr, prior_weight=32.0)
            em_b = OnlineSoftEMEstimator(ol, num_em_iters=2, num_cg_iters=10)
            run_online_lmmse_system(ol, y_b, h_b, x_b, s_b, pilots, track2_em=em_b, bootstrap_with_em=True)
            r_ol = eval_grid(lambda y, s: ol.predict_pilot_only(y, pilots, 10**(-s/10)), ev, device)
            r_em = eval_grid(lambda y, s: OnlineSoftEMEstimator(ol, num_em_iters=3, num_cg_iters=12).predict(y, pilots, 10**(-s/10)), ev, device)

            for mn, rr in [
                ("ChannelMAE_TTT", r_cm),
                ("UnifiedDDNet_N2N", r_ud),
                ("OS_EB_LMMSE", r_ol),
                ("Track2_OS_SoftEM", r_em),
            ]:
                eff_rows.append({"shift": shift, "n_tti": n_tti, "method": mn, "mse_15db": rr[15.0], "mse_20db": rr[20.0], "mse_avg": float(np.mean(list(rr.values())))})
            print(f"  [{shift} | N={n_tti:5d}] 15dB MSE: CMAE={r_cm[15.0]:.5f} | UDD={r_ud[15.0]:.5f} | OSEB={r_ol[15.0]:.5f} | SoftEM={r_em[15.0]:.5f}")
    pd.DataFrame(eff_rows).to_csv(out_dir / "data_efficiency.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--explore-dir", type=str, default="runs/exp02_explore")
    parser.add_argument("--out-dir", type=str, default="runs/exp03_stress")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_continual_experiment(Path(args.data_dir), out_dir, args.device)
    run_low_snr_and_ood_and_efficiency(Path(args.data_dir), Path(args.repro_dir), Path(args.explore_dir), out_dir, args.device)
    print(f"\nSaved stress & continual results to {out_dir}")


if __name__ == "__main__":
    main()
