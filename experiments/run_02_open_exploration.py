"""Experiment 02: Systematic Open-Ended Exploration Across System Stages A-H.

Evaluates on BOTH core shifts (RT4->RT2 and UMa->UMi) under identical paired data and noise:
  [Baselines]
    - ChannelMAE_Pretrained / ChannelMAE_TTT_Official (from Exp 01)
    - LS / ALMMSE_OracleSep / JointOracleLMMSE / GenieLMMSE_Paper / DDCE_Hard3

  [Stage E/C/G Surgical Ablations on ChannelMAE]
    - M01: ChannelMAE + MaskedOnlyLoss (fix unmasked noise-overfitting bug)
    - M02: ChannelMAE + MaskedOnly + SoftConfWeight (confidence-weighted N2N)

  [Stage B/D/E/F/G/H: Unified Single-Branch Delay-Doppler Neural Estimator (Track 1 Pilot-Only)]
    - M03: UnifiedDDNet_Pretrained (zero-shot before online adaptation)
    - M04: UnifiedDDNet_Online_N2N_Basic (no replay, no multi-SNR inject -> isolates unified arch + N2N)
    - M05: UnifiedDDNet_Online_N2N_Full (masked N2N + soft conf + multi-SNR inject + 256-frame replay + EMA)
    - M06: UnifiedDDNet_Online_N2N_Full_BlindSNR (zero SNR knowledge, blind pilot-IFFT noise est.)

  [Stage A/B/D/E/H: Online Self-Supervised Empirical Bayes LMMSE (Track 1 Pilot-Only)]
    - M07: OS_LMMSE_Sep (online separable R_t (x) R_f)
    - M08: OS_LMMSE_Joint (online raw full joint 1008x144)
    - M09: OS_EB_LMMSE_Warm (shrinkage joint+sep, warm-started from offline cov)
    - M10: OS_EB_LMMSE_ColdStart (shrinkage joint+sep, ZERO offline pretraining!)
    - M11: OS_EB_LMMSE_EMBoot (EM-bootstrapped covariance learning -> cleaner online targets!)
    - M12: OS_EB_LMMSE_BlindSNR (100% blind SNR!)

  [Cross-Stage Joint Optimization (Track 1 Pilot-Only)]
    - M13: Hybrid_OSEB_LMMSE_Plus_DDRefiner (analytical online EB-LMMSE + online Delay-Doppler neural refiner!)
    - M14: Hybrid_OSEB_LMMSE_Plus_DDRefiner_BlindSNR (100% blind SNR!)

  [Track 2: Full-Frame Legal-Input Estimators H_hat(Y, X_p)]
    - T2_01: Track2_OS_SoftEM_Wiener (online EB-LMMSE cov + 3-iter Soft-QPSK 2D Wiener PCG, uncoded!)
    - T2_02: Track2_OS_SoftEM_Wiener_BlindSNR (100% blind SNR!)
    - T2_03: Track2_OS_LDPC_TurboEM (online EB-LMMSE cov + 5G LDPC-coded Turbo-EM!)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.metrics import complex_mse_torch, mse_gain_db
from channel_adapt.neural_models import (
    ChannelMAEReplica,
    HybridDelayDopplerRefiner,
    UnifiedDelayDopplerNet,
    count_parameters,
)
from channel_adapt.online_lmmse import OnlineLMMSEConfig, OnlineSelfSupervisedLMMSE
from channel_adapt.online_trainers import (
    _pilot_mask_tensor,
    pretrain_unified_net,
    run_online_channelmae,
    run_online_hybrid_lmmse_neural,
    run_online_lmmse_system,
    run_online_unified_n2n,
)
from channel_adapt.semiblind_em import OnlineSoftEMEstimator
from channel_adapt.symbol_recovery import LDPCRecoveryHelper, estimate_noise_var_from_pilots


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Tuple[Dict[float, float], float]:
    """Return ({snr: complex_mse}, avg_infer_ms_per_frame)."""
    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    snr_all = data["snr_db"]
    res: Dict[float, float] = {}
    total_frames = 0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb = y_all[bidx].to(dev)
            hb = h_all[bidx].to(dev)
            h_pred = predict_fn(yb, float(snr))
            mses.append(float(complex_mse_torch(hb, h_pred).item()))
            total_frames += len(bidx)
        res[float(snr)] = float(np.mean(mses))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_per_frame = 1000.0 * (time.perf_counter() - t0) / max(1, total_frames)
    return res, ms_per_frame


def run_shift_exploration(
    name: str,
    offline_train_path: Path,
    online_stream_path: Path,
    online_eval_path: Path,
    repro_dir: Path,
    out_dir: Path,
    epochs_unified: int,
    device: str,
    run_ldpc_eval: bool = True,
):
    print(f"\n{'=' * 90}\n[EXPLORE] Shift: {name}\n{'=' * 90}")
    torch.manual_seed(42)
    np.random.seed(42)

    tr = load_dataset_h5(offline_train_path)
    on_st = load_dataset_h5(online_stream_path)
    ev_on = load_dataset_h5(online_eval_path)
    pilots = torch.from_numpy(tr["pilots"]).to(device)

    n_tr = tr["h"].shape[0]
    n_val = n_tr // 10
    h_tr = torch.from_numpy(tr["h"][n_val:])
    y_tr = torch.from_numpy(tr["y"][n_val:])
    x_tr = torch.from_numpy(tr["x"][n_val:])
    snr_tr = torch.from_numpy(tr["snr_db"][n_val:])
    h_val = torch.from_numpy(tr["h"][:n_val])
    y_val = torch.from_numpy(tr["y"][:n_val])
    snr_val = torch.from_numpy(tr["snr_db"][:n_val])

    y_on = torch.from_numpy(on_st["y"])
    h_on = torch.from_numpy(on_st["h"])
    x_on = torch.from_numpy(on_st["x"])
    snr_on = torch.from_numpy(on_st["snr_db"])

    rows = []
    meta_rows = []
    curves: Dict[str, List[float]] = {}

    def record(track: str, method: str, res: Dict[float, float], infer_ms: float, adapt_sec: float, params: int, online_summary: Dict):
        for snr, cmse in res.items():
            rows.append(
                {
                    "shift": name,
                    "track": track,
                    "method": method,
                    "snr_db": snr,
                    "complex_mse": cmse,
                    "real_stacked_mse": 0.5 * cmse,
                }
            )
        meta_rows.append(
            {
                "shift": name,
                "track": track,
                "method": method,
                "params": params,
                "adapt_sec": adapt_sec,
                "infer_ms_per_frame": infer_ms,
                **online_summary,
                **{f"mse_{int(k)}db": v for k, v in res.items()},
                "mse_avg_0_20db": float(np.mean(list(res.values()))),
                "mse_avg_10_20db": float(np.mean([res[10.0], res[15.0], res[20.0]])),
            }
        )
        s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())])
        print(f"  [{track:<6}] {method:<36} -> {s_str} | adapt={adapt_sec:5.2f}s | inf={infer_ms:.3f}ms/f")

    # ------------------------------------------------------------------
    # A. Load pretrained ChannelMAE from Exp 01 & run surgical ablations
    # ------------------------------------------------------------------
    cmae_ckpt = repro_dir / "checkpoints" / f"channelmae_{name}.pt"
    cmae_base = ChannelMAEReplica()
    cmae_base.load_state_dict(torch.load(cmae_ckpt, map_location=device, weights_only=True))
    cmae_base.to(device).eval()
    cmae_params, _ = count_parameters(cmae_base)

    out_cmae_off = run_online_channelmae(
        cmae_base, y_on, h_on, x_on, snr_on, pilots, masked_only_loss=False, soft_conf_weight=False, device=device
    )
    res, ms = eval_grid(lambda y, s: out_cmae_off["model"].main_branch(extract_pilot_ls(y, pilots)), ev_on, device)
    record("Track1", "ChannelMAE_TTT_Official", res, ms, out_cmae_off["elapsed_sec"], cmae_params, out_cmae_off["summary"])
    curves["ChannelMAE_TTT_Official"] = out_cmae_off["batch_mses"]

    out_m01 = run_online_channelmae(
        cmae_base, y_on, h_on, x_on, snr_on, pilots, masked_only_loss=True, soft_conf_weight=False, device=device
    )
    res, ms = eval_grid(lambda y, s: out_m01["model"].main_branch(extract_pilot_ls(y, pilots)), ev_on, device)
    record("Track1", "M01_ChannelMAE_MaskedLossOnly", res, ms, out_m01["elapsed_sec"], cmae_params, out_m01["summary"])

    out_m02 = run_online_channelmae(
        cmae_base, y_on, h_on, x_on, snr_on, pilots, masked_only_loss=True, soft_conf_weight=True, device=device
    )
    res, ms = eval_grid(lambda y, s: out_m02["model"].main_branch(extract_pilot_ls(y, pilots)), ev_on, device)
    record("Track1", "M02_ChannelMAE_Masked_SoftConf", res, ms, out_m02["elapsed_sec"], cmae_params, out_m02["summary"])

    # ------------------------------------------------------------------
    # B. Unified Single-Branch Delay-Doppler Neural Net (Track 1)
    # ------------------------------------------------------------------
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    udd_ckpt = ckpt_dir / f"unified_ddnet_{name}.pt"
    udd_base = UnifiedDelayDopplerNet(channels=32, num_blocks=5, snr_dim=32)
    udd_params, _ = count_parameters(udd_base)
    if udd_ckpt.exists():
        udd_base.load_state_dict(torch.load(udd_ckpt, map_location=device, weights_only=True))
        udd_base.to(device).eval()
    else:
        t0 = time.perf_counter()
        hist = pretrain_unified_net(
            udd_base, h_tr, y_tr, x_tr, snr_tr, pilots, h_val, y_val, snr_val,
            epochs=epochs_unified, batch_size=64, lr=2e-3, device=device, multi_snr_aug=True
        )
        print(f"  Pretrained UnifiedDDNet ({udd_params:,} params) in {time.perf_counter()-t0:.1f}s | best val={min(hist['val_mse']):.6f}")
        torch.save(udd_base.state_dict(), udd_ckpt)
        udd_base.eval()

    def _pred_udd(model, y, snr_db, blind=False):
        hp = extract_pilot_ls(y, pilots)
        nv = estimate_noise_var_from_pilots(hp) if blind else 10.0 ** (-snr_db / 10.0)
        h_obs = torch.zeros_like(y)
        h_obs[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        h_obs[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return model(h_obs, _pilot_mask_tensor(y.shape[0], y.device), nv)

    res, ms = eval_grid(lambda y, s: _pred_udd(udd_base, y, s, False), ev_on, device)
    record("Track1", "M03_UnifiedDDNet_Pretrained", res, ms, 0.0, udd_params, {})

    out_m04 = run_online_unified_n2n(
        udd_base, y_on, h_on, x_on, snr_on, pilots,
        lr=5e-4, aug_times=4, replay_capacity=0, replay_batch=0, multi_snr_inject=False, ema_decay=0.95, device=device
    )
    res, ms = eval_grid(lambda y, s: _pred_udd(out_m04["model"], y, s, False), ev_on, device)
    record("Track1", "M04_UnifiedDDNet_N2N_Basic", res, ms, out_m04["elapsed_sec"], udd_params, out_m04["summary"])

    out_m05 = run_online_unified_n2n(
        udd_base, y_on, h_on, x_on, snr_on, pilots,
        lr=5e-4, aug_times=4, replay_capacity=256, replay_batch=32, multi_snr_inject=True, ema_decay=0.96, device=device
    )
    res, ms = eval_grid(lambda y, s: _pred_udd(out_m05["model"], y, s, False), ev_on, device)
    record("Track1", "M05_UnifiedDDNet_N2N_Full", res, ms, out_m05["elapsed_sec"], udd_params, out_m05["summary"])
    curves["M05_UnifiedDDNet_N2N_Full"] = out_m05["batch_mses"]

    out_m06 = run_online_unified_n2n(
        udd_base, y_on, h_on, x_on, snr_on, pilots,
        lr=5e-4, aug_times=4, replay_capacity=256, replay_batch=32, multi_snr_inject=True, ema_decay=0.96, blind_snr=True, device=device
    )
    res, ms = eval_grid(lambda y, s: _pred_udd(out_m06["model"], y, s, True), ev_on, device)
    record("Track1", "M06_UnifiedDDNet_N2N_BlindSNR", res, ms, out_m06["elapsed_sec"], udd_params, out_m06["summary"])

    # ------------------------------------------------------------------
    # C. Online Self-Supervised Empirical Bayes LMMSE (Track 1)
    # ------------------------------------------------------------------
    cov_params = 1008 * 144 * 2  # real-equiv count of R_{H, Hp} complex entries

    def run_lmmse_variant(tag: str, cfg: OnlineLMMSEConfig, warm: bool = True, boot_em: bool = False):
        ol = OnlineSelfSupervisedLMMSE(cfg)
        if warm:
            ol.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
        em_boot = OnlineSoftEMEstimator(ol, num_em_iters=2, num_cg_iters=10) if boot_em else None
        out = run_online_lmmse_system(
            ol, y_on, h_on, x_on, snr_on, pilots, batch_size=32, track2_em=em_boot, bootstrap_with_em=boot_em
        )
        res, ms = eval_grid(
            lambda y, s: ol.predict_pilot_only(y, pilots, None if cfg.blind_snr else 10.0 ** (-s / 10.0)),
            ev_on,
            device,
        )
        record("Track1", tag, res, ms, out["elapsed_sec"], cov_params, out["summary"])
        curves[tag] = out["batch_mses"]
        return ol, out

    run_lmmse_variant("M07_OS_LMMSE_Sep", OnlineLMMSEConfig(mode="sep", recovery="soft_em", forgetting=0.998, device=device))
    run_lmmse_variant("M08_OS_LMMSE_Joint", OnlineLMMSEConfig(mode="joint", recovery="soft_em", forgetting=0.998, device=device))
    ol_warm, _ = run_lmmse_variant(
        "M09_OS_EB_LMMSE_Warm",
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, device=device),
        warm=True,
    )
    run_lmmse_variant(
        "M10_OS_EB_LMMSE_ColdStart",
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, device=device),
        warm=False,
    )
    ol_emboot, _ = run_lmmse_variant(
        "M11_OS_EB_LMMSE_EMBoot",
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, device=device),
        warm=True,
        boot_em=True,
    )
    ol_blind, _ = run_lmmse_variant(
        "M12_OS_EB_LMMSE_BlindSNR",
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, blind_snr=True, device=device),
        warm=True,
        boot_em=True,
    )

    # ------------------------------------------------------------------
    # D. Cross-Stage Joint Optimization: Hybrid OS-EB-LMMSE + Online DD-Refiner (Track 1)
    # ------------------------------------------------------------------
    ol_hyb = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, device=device)
    )
    ol_hyb.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
    em_for_hyb = OnlineSoftEMEstimator(ol_hyb, num_em_iters=2, num_cg_iters=10)
    refiner = HybridDelayDopplerRefiner(channels=24, num_blocks=4, snr_dim=24)
    ref_params, _ = count_parameters(refiner)
    out_m13 = run_online_hybrid_lmmse_neural(
        ol_hyb, refiner, y_on, h_on, x_on, snr_on, pilots,
        batch_size=32, lr=5e-4, replay_capacity=256, replay_batch=32,
        multi_snr_inject=True, ema_decay=0.96, bootstrap_em=em_for_hyb, device=device
    )

    def _pred_hybrid(ol_m, ref_m, y, s, blind=False):
        hp = extract_pilot_ls(y, pilots)
        nv = estimate_noise_var_from_pilots(hp) if blind else 10.0 ** (-s / 10.0)
        hb = ol_m.predict_pilot_only(y, pilots, nv)
        h_obs = torch.zeros_like(y)
        h_obs[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        h_obs[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return ref_m(hb, h_obs, _pilot_mask_tensor(y.shape[0], y.device), nv)

    res, ms = eval_grid(lambda y, s: _pred_hybrid(ol_hyb, out_m13["refiner"], y, s, False), ev_on, device)
    record("Track1", "M13_Hybrid_OSEB_LMMSE_DDRefiner", res, ms, out_m13["elapsed_sec"], cov_params + ref_params, out_m13["summary"])
    curves["M13_Hybrid_OSEB_LMMSE_DDRefiner"] = out_m13["batch_mses"]

    # Blind SNR version of Hybrid
    ol_hyb_b = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", forgetting=0.998, shrink_tau=256.0, blind_snr=True, device=device)
    )
    ol_hyb_b.warm_start_from_offline(h_tr[:4000], prior_weight=32.0)
    em_for_hyb_b = OnlineSoftEMEstimator(ol_hyb_b, num_em_iters=2, num_cg_iters=10)
    refiner_b = HybridDelayDopplerRefiner(channels=24, num_blocks=4, snr_dim=24)
    out_m14 = run_online_hybrid_lmmse_neural(
        ol_hyb_b, refiner_b, y_on, h_on, x_on, snr_on, pilots,
        batch_size=32, lr=5e-4, replay_capacity=256, replay_batch=32,
        multi_snr_inject=True, ema_decay=0.96, bootstrap_em=em_for_hyb_b, device=device
    )
    res, ms = eval_grid(lambda y, s: _pred_hybrid(ol_hyb_b, out_m14["refiner"], y, s, True), ev_on, device)
    record("Track1", "M14_Hybrid_OSEB_DDRefiner_BlindSNR", res, ms, out_m14["elapsed_sec"], cov_params + ref_params, out_m14["summary"])

    # ------------------------------------------------------------------
    # E. Track 2: Full-Frame Legal-Input Estimators H_hat(Y, X_p)
    # ------------------------------------------------------------------
    # Uncoded Soft-EM 2D Wiener PCG (using strictly online-adapted ol_emboot!)
    em_t2 = OnlineSoftEMEstimator(ol_emboot, num_em_iters=3, num_cg_iters=12, use_ldpc=False)
    res, ms = eval_grid(lambda y, s: em_t2.predict(y, pilots, 10.0 ** (-s / 10.0)), ev_on, device)
    record("Track2", "T2_01_OS_SoftEM_Wiener_Uncoded", res, ms, out_m13["elapsed_sec"], cov_params, {})

    # Blind-SNR Uncoded Soft-EM
    em_t2_b = OnlineSoftEMEstimator(ol_blind, num_em_iters=3, num_cg_iters=12, use_ldpc=False)
    res, ms = eval_grid(lambda y, s: em_t2_b.predict(y, pilots, None), ev_on, device)
    record("Track2", "T2_02_OS_SoftEM_Wiener_BlindSNR", res, ms, out_m14["elapsed_sec"], cov_params, {})

    # Hybrid Track 2: Initialize Soft-EM with M13 Hybrid Pilot-Only + 3-iter Soft-EM
    res, ms = eval_grid(
        lambda y, s: em_t2.predict(y, pilots, 10.0 ** (-s / 10.0), h_init=_pred_hybrid(ol_hyb, out_m13["refiner"], y, s, False)),
        ev_on,
        device,
    )
    record("Track2", "T2_03_HybridInit_SoftEM_Uncoded", res, ms, out_m13["elapsed_sec"], cov_params + ref_params, {})

    # LDPC-Coded Turbo-EM (uses standard 5G LDPC receiver decoder in final E-step)
    if run_ldpc_eval:
        ldpc_helper = LDPCRecoveryHelper(num_iter=10)
        em_ldpc = OnlineSoftEMEstimator(ol_emboot, num_em_iters=3, num_cg_iters=12, use_ldpc=True, ldpc_helper=ldpc_helper)
        res, ms = eval_grid(lambda y, s: em_ldpc.predict(y, pilots, 10.0 ** (-s / 10.0)), ev_on, device, batch_size=256)
        record("Track2", "T2_04_OS_LDPC_TurboEM", res, ms, out_m13["elapsed_sec"], cov_params, {})

    with open(out_dir / f"curves_{name}.json", "w") as f:
        json.dump(curves, f)

    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--out-dir", type=str, default="runs/exp02_explore")
    parser.add_argument("--epochs-unified", type=int, default=60)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-ldpc", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    repro_dir = Path(args.repro_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r1, m1 = run_shift_exploration(
        "rt4_to_rt2",
        data_dir / "rt4_offline_train.h5",
        data_dir / "rt2_online.h5",
        data_dir / "rt2_eval.h5",
        repro_dir,
        out_dir,
        epochs_unified=args.epochs_unified,
        device=args.device,
        run_ldpc_eval=not args.no_ldpc,
    )
    r2, m2 = run_shift_exploration(
        "uma_to_umi",
        data_dir / "uma_offline_train.h5",
        data_dir / "umi_online.h5",
        data_dir / "umi_eval.h5",
        repro_dir,
        out_dir,
        epochs_unified=args.epochs_unified,
        device=args.device,
        run_ldpc_eval=not args.no_ldpc,
    )
    pd.concat([r1, r2], ignore_index=True).to_csv(out_dir / "explore_results.csv", index=False)
    pd.concat([m1, m2], ignore_index=True).to_csv(out_dir / "explore_summary.csv", index=False)
    print(f"\nSaved exploration results to {out_dir}")


if __name__ == "__main__":
    main()
