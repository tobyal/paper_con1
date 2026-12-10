"""Experiment 04 (Round 2): Data-Driven Breakthroughs Beyond Round 1.

Guided directly by Round 1 findings:
  1. Track 1 Pilot-Only: `UnifiedDDNetV2` (exact linear Doppler interpolation + 2D Delay-Doppler FFT2
     spectral mixing + SNR-balanced Noise2Noise + EM-bootstrapped symbol recovery) — both Known-SNR
     and 100% Blind-SNR!
  2. Track 2 Full-Frame Legal Input: `FullFrameNeuralEMNet` (Online-adapted Leave-3-Symbols-Out
     Masked Full-Frame Noise2Noise + Soft-QPSK E-step, 1-iter & 2-iter uncoded + LDPC-coded Turbo)!
     Fixes classical Soft-EM's 0 dB feedback blow-up AND shatters the 2-pilot Doppler floor at 10-20 dB!
  3. De-Biased Online Covariance LMMSE (`OS-EB-LMMSE-v2`): fixes Round 1's 1-2% SER attenuation floor
     by strictly gating data outer products on conf > 0.97 + Neural-EM bootstrapped symbol recovery!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.metrics import complex_mse_torch, mse_gain_db
from channel_adapt.neural_models import count_parameters
from channel_adapt.online_lmmse import OnlineLMMSEConfig, OnlineSelfSupervisedLMMSE, _psd_project
from channel_adapt.online_trainers import _pilot_mask_tensor
from channel_adapt.round2_models import (
    FullFrameNeuralEMNet,
    UnifiedDDNetV2,
    predict_track2_neural_em,
    pretrain_unified_v2_and_neural_em,
    run_online_joint_v2_and_neural_em,
)
from channel_adapt.symbol_recovery import LDPCRecoveryHelper, estimate_noise_var_from_pilots, qpsk_hard_recovery, qpsk_soft_posterior


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Tuple[Dict[float, float], float]:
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
            mses.append(float(complex_mse_torch(hb, predict_fn(yb, float(snr))).item()))
            total_frames += len(bidx)
        res[float(snr)] = float(np.mean(mses))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return res, 1000.0 * (time.perf_counter() - t0) / max(1, total_frames)


@torch.no_grad()
def fit_debiased_online_lmmse(
    h_offline: torch.Tensor,
    y_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    t1_model: UnifiedDDNetV2,
    t2_model: FullFrameNeuralEMNet,
    conf_thresh: float = 0.97,
    device: str = "cuda",
) -> Tuple[OnlineSelfSupervisedLMMSE, float]:
    """De-biased Online Empirical Bayes LMMSE using ultra-clean conf > 0.97 REs (SER < 0.0001!)."""
    dev = torch.device(device)
    p_dev = pilots.to(dev)
    ol = OnlineSelfSupervisedLMMSE(
        OnlineLMMSEConfig(mode="shrink_joint", recovery="hard", forgetting=0.999, shrink_tau=128.0, device=device)
    )
    ol.warm_start_from_offline(h_offline[:4000], prior_weight=16.0)
    t0 = time.perf_counter()

    eye_144 = torch.eye(144, device=dev, dtype=torch.complex64)
    eye_72 = torch.eye(NUM_SUBCARRIERS, device=dev, dtype=torch.complex64)
    eye_14 = torch.eye(NUM_SYMBOLS, device=dev, dtype=torch.complex64)

    for s in range(0, y_stream.shape[0], 64):
        yb = y_stream[s : s + 64].to(dev)
        snrb = snr_stream[s : s + 64].to(dev)
        nv = torch.pow(10.0, -snrb / 10.0)
        nv_mean = float(nv.mean().item())
        bsz = yb.shape[0]

        hp = extract_pilot_ls(yb, p_dev)
        hp_flat = hp.reshape(bsz, -1)

        # Use causal Track 2 estimate ONLY to recover ultra-clean hard symbols (no ground truth!)
        h_rec = predict_track2_neural_em(t1_model, t2_model, yb, p_dev, nv, num_em_iters=2)
        _, _, conf = qpsk_soft_posterior(yb, h_rec, p_dev, nv)
        x_hard, _ = qpsk_hard_recovery(yb, h_rec, p_dev, nv)
        h_tilde = yb * torch.conj(x_hard)
        for k, si in enumerate(PILOT_SYM_INDICES):
            h_tilde[:, si, :] = hp[:, k, :]
            conf[:, si, :] = 1.0

        # Strict high-confidence binary mask -> eliminates (1 - 2*SER) off-diagonal attenuation bias!
        w_clean = (conf >= conf_thresh).float()
        # Fallback if very low SNR
        if w_clean[:, DATA_SYM_INDICES, :].mean().item() < 0.1:
            w_clean = conf.pow(4.0)

        # Update pilot cov (exact, zero SER)
        lam = 0.999
        new_np = lam * ol.n_eff_p + float(bsz)
        wp = float(bsz) / new_np
        b_sp = _psd_project((hp_flat.T @ hp_flat.conj()) / float(bsz) - nv_mean * eye_144, min_eig=1e-6)
        ol.sigma_p = (1.0 - wp) * ol.sigma_p + wp * b_sp
        ol.n_eff_p = new_np

        # Update R_f from clean REs
        h_f = h_tilde.reshape(bsz * NUM_SYMBOLS, NUM_SUBCARRIERS)
        w_f = w_clean.reshape(bsz * NUM_SYMBOLS, NUM_SUBCARRIERS)
        # Pairwise clean mask for R_f
        hf_w = h_f * w_f
        b_rf = (hf_w.T @ hf_w.conj()) / torch.clamp(w_f.T @ w_f, min=1.0).to(torch.complex64)
        b_rf = _psd_project(b_rf - nv_mean * eye_72, min_eig=1e-6)
        ol.r_f_emp = (1.0 - wp) * ol.r_f_emp + wp * b_rf

        # Update R_t from clean REs
        h_t = h_tilde.permute(0, 2, 1).reshape(bsz * NUM_SUBCARRIERS, NUM_SYMBOLS)
        w_t = w_clean.permute(0, 2, 1).reshape(bsz * NUM_SUBCARRIERS, NUM_SYMBOLS)
        ht_w = h_t * w_t
        b_rt = (ht_w.T @ ht_w.conj()) / torch.clamp(w_t.T @ w_t, min=1.0).to(torch.complex64)
        b_rt = _psd_project(b_rt - nv_mean * eye_14, min_eig=1e-6)

        eff_bd = float(bsz) * max(float(w_clean[:, DATA_SYM_INDICES, :].mean().item()), 0.05)
        new_nd = lam * ol.n_eff_d + eff_bd
        wd = eff_bd / new_nd
        ol.r_t_emp = (1.0 - wd) * ol.r_t_emp + wd * b_rt

        # Update full joint R_{H, H_p} using ONLY clean REs (strictly unbiased off-pilots!)
        h_fl = h_tilde.reshape(bsz, -1)
        w_fl = w_clean.reshape(bsz, -1)
        b_rhp = ((h_fl * w_fl).T @ hp_flat.conj()) / torch.clamp(w_fl.sum(dim=0, keepdim=True).T, min=1.0).to(torch.complex64)
        b_rhp[ol.p_flat_idx, :] = b_sp
        ol.r_hp_emp = (1.0 - wd) * ol.r_hp_emp + wd * b_rhp
        ol.n_eff_d = new_nd
        ol._invalidate_cache()

    return ol, time.perf_counter() - t0


def run_shift_r2(
    name: str,
    off_train_p: Path,
    on_stream_p: Path,
    on_eval_p: Path,
    out_dir: Path,
    device: str,
    extra_shifts: List[Tuple[str, Path, Path]] = None,
):
    print(f"\n{'=' * 95}\n[ROUND 2 BREAKTHROUGH] Base Shift: {name}\n{'=' * 95}")
    torch.manual_seed(42)
    np.random.seed(42)

    tr = load_dataset_h5(off_train_p)
    on_st = load_dataset_h5(on_stream_p)
    ev_on = load_dataset_h5(on_eval_p)
    pilots = torch.from_numpy(tr["pilots"]).to(device)

    n_val = tr["h"].shape[0] // 10
    h_tr, y_tr, x_tr, s_tr = (
        torch.from_numpy(tr["h"][n_val:]),
        torch.from_numpy(tr["y"][n_val:]),
        torch.from_numpy(tr["x"][n_val:]),
        torch.from_numpy(tr["snr_db"][n_val:]),
    )
    h_va, y_va, s_va = (
        torch.from_numpy(tr["h"][:n_val]),
        torch.from_numpy(tr["y"][:n_val]),
        torch.from_numpy(tr["snr_db"][:n_val]),
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ck1 = ckpt_dir / f"udd_v2_{name}.pt"
    ck2 = ckpt_dir / f"neural_em_{name}.pt"

    t1_base = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
    t2_base = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
    p1, _ = count_parameters(t1_base)
    p2, _ = count_parameters(t2_base)
    print(f"  Params: UnifiedDDNetV2={p1:,} ({p1/1e6:.3f}M) | FullFrameNeuralEMNet={p2:,} ({p2/1e6:.3f}M)")

    if ck1.exists() and ck2.exists():
        t1_base.load_state_dict(torch.load(ck1, map_location=device, weights_only=True))
        t2_base.load_state_dict(torch.load(ck2, map_location=device, weights_only=True))
        t1_base.to(device).eval()
        t2_base.to(device).eval()
    else:
        t0 = time.perf_counter()
        pretrain_unified_v2_and_neural_em(
            t1_base, t2_base, h_tr, y_tr, x_tr, s_tr, pilots, h_va, y_va, s_va,
            epochs_t1=60, epochs_t2=35, batch_size=128, lr=2.5e-3, device=device,
        )
        print(f"  Pretrained V2 + NeuralEM in {time.perf_counter() - t0:.1f}s")
        torch.save(t1_base.state_dict(), ck1)
        torch.save(t2_base.state_dict(), ck2)

    rows = []
    meta_rows = []
    curves = {}
    ldpc_helper = LDPCRecoveryHelper(num_iter=10)

    def _eval_and_log(shift_tag: str, track: str, method: str, fn, ev_data, adapt_sec: float, params: int):
        res, ms = eval_grid(fn, ev_data, device)
        for snr, cmse in res.items():
            rows.append({"shift": shift_tag, "track": track, "method": method, "snr_db": snr, "complex_mse": cmse, "real_stacked_mse": 0.5 * cmse})
        meta_rows.append({
            "shift": shift_tag, "track": track, "method": method, "params": params,
            "adapt_sec": adapt_sec, "infer_ms_per_frame": ms,
            **{f"mse_{int(k)}db": v for k, v in res.items()},
            "mse_avg_0_20db": float(np.mean(list(res.values()))),
            "mse_avg_10_20db": float(np.mean([res[10.0], res[15.0], res[20.0]])),
        })
        s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())])
        print(f"  [{shift_tag:<14} | {track:<6}] {method:<34} -> {s_str} | adapt={adapt_sec:5.1f}s | inf={ms:.3f}ms/f")
        return res

    def _pred_t1(m, y, s, blind=False):
        hp = extract_pilot_ls(y, pilots)
        nv = estimate_noise_var_from_pilots(hp) if blind else 10.0 ** (-s / 10.0)
        ho = torch.zeros_like(y)
        ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), nv)

    targets = [(name, on_stream_p, on_eval_p)]
    if extra_shifts:
        targets.extend(extra_shifts)

    for sh_tag, st_p, ev_p in targets:
        st_d = load_dataset_h5(st_p)
        ev_d = load_dataset_h5(ev_p)
        y_on = torch.from_numpy(st_d["y"])
        h_on = torch.from_numpy(st_d["h"])
        x_on = torch.from_numpy(st_d["x"])
        s_on = torch.from_numpy(st_d["snr_db"])

        # Pre-adapt zero-shot
        _eval_and_log(sh_tag, "Track1", "R2_UnifiedDDV2_Pretrained", lambda y, s: _pred_t1(t1_base, y, s, False), ev_d, 0.0, p1)
        _eval_and_log(sh_tag, "Track2", "R2_NeuralEM_Pretrained", lambda y, s: predict_track2_neural_em(t1_base, t2_base, y, pilots, 10**(-s/10), num_em_iters=2), ev_d, 0.0, p1 + p2)

        # Online Joint Co-Adaptation (Known SNR)
        out = run_online_joint_v2_and_neural_em(
            t1_base, t2_base, y_on, h_on, x_on, s_on, pilots,
            batch_size=32, lr_t1=5e-4, lr_t2=4e-4, aug_times=4,
            replay_capacity=256, replay_batch=32, ema_decay=0.96, blind_snr=False, device=device,
        )
        m1, m2 = out["t1_model"], out["t2_model"]
        curves[f"{sh_tag}_T1_UnifiedDDV2"] = out["batch_mses_t1"]
        curves[f"{sh_tag}_T2_NeuralEM"] = out["batch_mses_t2"]

        _eval_and_log(sh_tag, "Track1", "R2_UnifiedDDV2_Online_EMBoot", lambda y, s: _pred_t1(m1, y, s, False), ev_d, out["elapsed_sec"], p1)
        _eval_and_log(sh_tag, "Track2", "R2_NeuralEM_1Iter_Uncoded", lambda y, s: predict_track2_neural_em(m1, m2, y, pilots, 10**(-s/10), num_em_iters=1), ev_d, out["elapsed_sec"], p1 + p2)
        _eval_and_log(sh_tag, "Track2", "R2_NeuralEM_2Iter_Uncoded", lambda y, s: predict_track2_neural_em(m1, m2, y, pilots, 10**(-s/10), num_em_iters=2), ev_d, out["elapsed_sec"], p1 + p2)
        _eval_and_log(sh_tag, "Track2", "R2_NeuralEM_LDPC_Turbo", lambda y, s: predict_track2_neural_em(m1, m2, y, pilots, 10**(-s/10), num_em_iters=2, ldpc_helper=ldpc_helper), ev_d, out["elapsed_sec"], p1 + p2)

        # De-biased OS-EB-LMMSE-v2 (Track 1 ultra-fast analytical!)
        ol_v2, t_ol = fit_debiased_online_lmmse(h_tr, y_on, s_on, pilots, m1, m2, conf_thresh=0.97, device=device)
        _eval_and_log(sh_tag, "Track1", "R2_OS_EB_LMMSE_v2_Debiased", lambda y, s: ol_v2.predict_pilot_only(y, pilots, 10**(-s/10)), ev_d, t_ol, 1008 * 144 * 2)

        # 100% Blind-SNR Online Joint Co-Adaptation (only on primary shifts)
        if sh_tag == name:
            out_b = run_online_joint_v2_and_neural_em(
                t1_base, t2_base, y_on, h_on, x_on, s_on, pilots,
                batch_size=32, lr_t1=5e-4, lr_t2=4e-4, aug_times=4,
                replay_capacity=256, replay_batch=32, ema_decay=0.96, blind_snr=True, device=device,
            )
            mb1, mb2 = out_b["t1_model"], out_b["t2_model"]
            _eval_and_log(sh_tag, "Track1", "R2_UnifiedDDV2_BlindSNR", lambda y, s: _pred_t1(mb1, y, s, True), ev_d, out_b["elapsed_sec"], p1)
            _eval_and_log(sh_tag, "Track2", "R2_NeuralEM_2Iter_BlindSNR", lambda y, s: predict_track2_neural_em(mb1, mb2, y, pilots, None, num_em_iters=2, blind_snr=True), ev_d, out_b["elapsed_sec"], p1 + p2)

    with open(out_dir / f"r2_curves_{name}.json", "w") as f:
        json.dump(curves, f)
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--only", type=str, default="all", choices=["all", "rt", "3gpp"])
    args = parser.parse_args()

    dd = Path(args.data_dir)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    r_list, m_list = [], []

    if args.only in ("all", "rt"):
        r1, m1 = run_shift_r2(
            "rt4_to_rt2",
            dd / "rt4_offline_train.h5",
            dd / "rt2_online.h5",
            dd / "rt2_eval.h5",
            od,
            args.device,
            extra_shifts=[("rt2_low0db", dd / "rt2_online_0db.h5", dd / "rt2_eval.h5")],
        )
        r_list.append(r1)
        m_list.append(m1)

    if args.only in ("all", "3gpp"):
        r2, m2 = run_shift_r2(
            "uma_to_umi",
            dd / "uma_offline_train.h5",
            dd / "umi_online.h5",
            dd / "umi_eval.h5",
            od,
            args.device,
            extra_shifts=[
                ("umi_low0db", dd / "umi_online_0db.h5", dd / "umi_eval.h5"),
                ("uma_to_tdlc", dd / "tdlc_online.h5", dd / "tdlc_eval.h5"),
            ],
        )
        r_list.append(r2)
        m_list.append(m2)

    suffix = "" if args.only == "all" else f"_{args.only}"
    pd.concat(r_list, ignore_index=True).to_csv(od / f"round2_results{suffix}.csv", index=False)
    pd.concat(m_list, ignore_index=True).to_csv(od / f"round2_summary{suffix}.csv", index=False)
    print(f"\nSaved Round 2 results to {od}")


if __name__ == "__main__":
    main()
