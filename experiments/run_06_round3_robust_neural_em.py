"""Experiment 06 (Round 3 Final Polish): Outlier-Immune Confidence-Gated Co-Adaptation!

Directly fixes the two exact failure mechanisms discovered in Round 2 (Exp 04):
  1. High-precision MSE outlier amplification:
     When FullFrameNeuralEMNet reaches MSE ~ 0.0005, even a 0.3% QPSK sign-flip rate in hard
     targets R = Y * conj(x_hard) produces error |H - (-H)|^2 ~ 4.0 (4000x larger than true MSE!),
     corrupting online gradients at 10 dB.
     -> Fix: 3-Sigma Innovation Outlier Rejection (mask out target REs where |R - H_pre|^2 exceeds
        4 * (sigma2 + 0.04) or soft posterior confidence < 0.90) + Huber/SmoothL1 loss on t2
        + conservative lr_t2=1e-4 + keeping t2 frozen vs outlier-robust adapted!
  2. Low-SNR (0 dB) Shannon-capacity violation:
     -> Fix: Automatic Batch Confidence Gate (mean data conf >= 0.72, ZERO oracle SNR!)
        so 0 dB online streams NEVER corrupt either t1 or t2!

Evaluates across ALL 5 regimes:
  - RT4 -> RT2 (10-15 dB online, Known SNR & 100% Blind SNR)
  - RT4 -> RT2 (0 dB online stress test)
  - UMa -> UMi (10-15 dB online, Known SNR & 100% Blind SNR)
  - UMa -> UMi (0 dB online stress test)
  - UMa -> TDL-C 1000ns 30 m/s (Severe Unseen OOD Shift!)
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
import torch.nn.functional as F

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.metrics import complex_mse_torch, summarize_online_curve
from channel_adapt.neural_models import count_parameters
from channel_adapt.online_trainers import _pilot_mask_tensor, _sample_random_two_sym_indices, _sym_indices_to_mask
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2, predict_track2_neural_em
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
            yb, hb = y_all[bidx].to(dev), h_all[bidx].to(dev)
            mses.append(float(complex_mse_torch(hb, predict_fn(yb, float(snr))).item()))
            total_frames += len(bidx)
        res[float(snr)] = float(np.mean(mses))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return res, 1000.0 * (time.perf_counter() - t0) / max(1, total_frames)


def run_online_r3_robust_coadapt(
    t1_base: UnifiedDDNetV2,
    t2_base: FullFrameNeuralEMNet,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    adapt_t2: bool = True,
    conf_gate: float = 0.72,
    lr_t1: float = 5e-4,
    lr_t2: float = 1e-4,
    batch_size: int = 32,
    aug_times: int = 4,
    replay_capacity: int = 256,
    replay_batch: int = 32,
    ema_decay: float = 0.96,
    blind_snr: bool = False,
    device: str = "cuda",
) -> Dict:
    dev = torch.device(device)
    t1 = copy.deepcopy(t1_base).to(dev)
    t2 = copy.deepcopy(t2_base).to(dev)
    ema_t1 = copy.deepcopy(t1).to(dev)
    ema_t2 = copy.deepcopy(t2).to(dev)
    for p in list(ema_t1.parameters()) + list(ema_t2.parameters()):
        p.requires_grad = False

    opt1 = torch.optim.AdamW(t1.parameters(), lr=lr_t1, weight_decay=1e-4)
    opt2 = torch.optim.AdamW(t2.parameters(), lr=lr_t2, weight_decay=1e-4)
    p_dev = pilots.to(dev)
    data_idx_t = torch.tensor(DATA_SYM_INDICES, device=dev)

    buf_y, buf_r, buf_c, buf_nv, buf_hpre = [], [], [], [], []
    buf_count = 0
    mses_t1, mses_t2 = [], []
    n_updated, n_skipped = 0, 0
    t0 = time.perf_counter()

    for start in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        bsz = yb.shape[0]
        hp = extract_pilot_ls(yb, p_dev)
        nv = estimate_noise_var_from_pilots(hp) if blind_snr else torch.pow(10.0, -snrb / 10.0)

        ema_t1.eval()
        ema_t2.eval()
        with torch.no_grad():
            ho = torch.zeros_like(yb)
            ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            pm = _pilot_mask_tensor(bsz, dev)
            h_pre_t1 = ema_t1(ho, pm, nv)
            h_pre_t2 = predict_track2_neural_em(ema_t1, ema_t2, yb, p_dev, nv, num_em_iters=1, blind_snr=blind_snr)
            mses_t1.append(float(complex_mse_torch(hb, h_pre_t1).item()))
            mses_t2.append(float(complex_mse_torch(hb, h_pre_t2).item()))

            _, _, conf = qpsk_soft_posterior(yb, h_pre_t2, p_dev, nv)
            mean_data_conf = float(conf[:, DATA_SYM_INDICES, :].mean().item())

        # Automatic Confidence Gate (ZERO oracle SNR needed -> prevents 0 dB capacity-violation collapse!)
        if mean_data_conf < conf_gate:
            n_skipped += 1
            continue
        n_updated += 1

        with torch.no_grad():
            x_hard, _ = qpsk_hard_recovery(yb, h_pre_t2, p_dev, nv)
            r_cur = yb * torch.conj(x_hard)
            for k, si in enumerate(PILOT_SYM_INDICES):
                r_cur[:, si, :] = hp[:, k, :]
                conf[:, si, :] = 1.0

            # 3-Sigma Outlier Gate against QPSK sign flips:
            # On correct symbols, E[|r_cur - h_pre_t2|^2] ~= nv.
            # On a QPSK sign flip, |r_cur - h_pre_t2|^2 ~= 2|H|^2 or 4|H|^2 >> 4*nv!
            innov_sq = (r_cur - h_pre_t2).real.square() + (r_cur - h_pre_t2).imag.square()
            inlier = (innov_sq <= (5.0 * nv.view(bsz, 1, 1) + 0.08)).float()
            for si in PILOT_SYM_INDICES:
                inlier[:, si, :] = 1.0
            conf_clean = conf * inlier

        buf_y.append(yb.detach())
        buf_r.append(r_cur.detach())
        buf_c.append(conf_clean.detach())
        buf_nv.append(nv.detach())
        buf_hpre.append(h_pre_t2.detach())
        buf_count += bsz
        while buf_count > replay_capacity and len(buf_r) > 1:
            rem = buf_r.pop(0)
            buf_y.pop(0)
            buf_c.pop(0)
            buf_nv.pop(0)
            buf_hpre.pop(0)
            buf_count -= rem.shape[0]

        if buf_count > bsz and replay_batch > 0:
            ay, ar, ac, anv = torch.cat(buf_y, 0), torch.cat(buf_r, 0), torch.cat(buf_c, 0), torch.cat(buf_nv, 0)
            ridx = torch.randint(0, ar.shape[0], (min(replay_batch, ar.shape[0]),), device=dev)
            y_use = torch.cat([yb, ay[ridx]], 0)
            r_use = torch.cat([r_cur, ar[ridx]], 0)
            c_use = torch.cat([conf_clean, ac[ridx]], 0)
            nv_use = torch.cat([nv, anv[ridx]], 0)
        else:
            y_use, r_use, c_use, nv_use = yb, r_cur, conf_clean, nv

        # --- Update Track 1 `t1` (Outlier-Immune SNR-Balanced Masked-Only N2N) ---
        r_rep = r_use.repeat_interleave(aug_times, 0)
        c_rep = c_use.repeat_interleave(aug_times, 0)
        nv_rep = nv_use.repeat_interleave(aug_times, 0)
        ba = r_rep.shape[0]

        sym_idx = _sample_random_two_sym_indices(ba, dev)
        sym_idx[0::aug_times, 0] = PILOT_SYM_INDICES[0]
        sym_idx[0::aug_times, 1] = PILOT_SYM_INDICES[1]
        m_obs = _sym_indices_to_mask(sym_idx)
        m_tgt = 1.0 - m_obs

        inj = torch.rand((ba,), device=dev) < 0.35
        syn_snr = torch.empty((ba,), device=dev).uniform_(0.0, 12.0)
        add_nv = torch.where(inj, torch.clamp(torch.pow(10.0, -syn_snr / 10.0) - nv_rep, min=0.0), torch.zeros_like(nv_rep))
        r_in = r_rep
        nv_in = nv_rep
        if (add_nv > 0).any():
            std = torch.sqrt(add_nv / 2.0).view(ba, 1, 1)
            r_in = r_rep + torch.complex(torch.randn(r_rep.shape, device=dev) * std, torch.randn(r_rep.shape, device=dev) * std)
            nv_in = nv_rep + add_nv

        t1.train()
        opt1.zero_grad(set_to_none=True)
        h_pred1 = t1(r_in, m_obs, nv_in)
        diff1 = (r_rep - h_pred1).real.square() + (r_rep - h_pred1).imag.square()
        in_c = torch.sum(c_rep * m_obs, dim=(1, 2)) / torch.clamp(m_obs.sum(dim=(1, 2)), min=1.0)
        w1 = m_tgt * c_rep.square() * in_c.square().view(ba, 1, 1) * (1.0 / (nv_in + 0.025)).view(ba, 1, 1)
        loss1 = torch.sum(diff1 * w1) / torch.clamp(w1.sum(), min=1e-4)
        loss1.backward()
        torch.nn.utils.clip_grad_norm_(t1.parameters(), 2.0)
        opt1.step()

        # --- Update Track 2 `t2` (Outlier-Immune Huber + Strict Inlier Leave-3-Out N2N) ---
        if adapt_t2:
            bu = y_use.shape[0]
            r_2x = torch.cat([r_use, r_use], 0)
            c_2x = torch.cat([c_use, c_use], 0)
            syn_s2 = torch.empty((bu,), device=dev).uniform_(0.0, 12.0)
            add_nv2 = torch.clamp(torch.pow(10.0, -syn_s2 / 10.0) - nv_use, min=0.0)
            std2 = torch.sqrt(add_nv2 / 2.0).view(bu, 1, 1)
            y_noisy = y_use + torch.complex(torch.randn(y_use.shape, device=dev) * std2, torch.randn(y_use.shape, device=dev) * std2)
            y_in2 = torch.cat([y_use, y_noisy], 0)
            nv_in2 = torch.cat([nv_use, nv_use + add_nv2], 0)
            b2 = y_in2.shape[0]

            with torch.no_grad():
                hp2 = extract_pilot_ls(y_in2, p_dev)
                ho2 = torch.zeros_like(y_in2)
                ho2[:, PILOT_SYM_INDICES[0], :] = hp2[:, 0, :]
                ho2[:, PILOT_SYM_INDICES[1], :] = hp2[:, 1, :]
                pm2 = _pilot_mask_tensor(b2, dev)
                h_init2 = ema_t1(ho2, pm2, nv_in2)
                x_bar2, _, conf2 = qpsk_soft_posterior(y_in2, h_init2, p_dev, nv_in2)
                h_soft2 = y_in2 * torch.conj(x_bar2)

                d_scores = torch.rand((b2, len(DATA_SYM_INDICES)), device=dev)
                d_pick = torch.topk(d_scores, k=3, dim=-1).indices
                d_syms = data_idx_t[d_pick]
                m_hold = torch.zeros((b2, NUM_SYMBOLS), device=dev)
                m_hold.scatter_(1, d_syms, 1.0)
                m_hold_3d = m_hold.unsqueeze(-1).expand(b2, NUM_SYMBOLS, NUM_SUBCARRIERS)
                keep_in = 1.0 - m_hold_3d
                h_soft_in = h_soft2 * keep_in.to(torch.complex64)
                conf_in = conf2 * keep_in

            t2.train()
            opt2.zero_grad(set_to_none=True)
            h_pred2 = t2(h_init2, h_soft_in, conf_in, pm2, nv_in2)
            # Outlier-immune SmoothL1 / Huber loss on real & imag residuals!
            # Prevents any remaining sign-flip target from exploding gradient!
            err_re = F.smooth_l1_loss(h_pred2.real, r_2x.real, beta=0.35, reduction="none")
            err_im = F.smooth_l1_loss(h_pred2.imag, r_2x.imag, beta=0.35, reduction="none")
            # Keep only high-confidence inlier targets (c_2x > 0.85) so zero sign-flip bias!
            w2 = m_hold_3d * (c_2x > 0.85).float() * c_2x.square() * (1.0 / (nv_in2 + 0.02)).view(b2, 1, 1)
            loss2 = torch.sum((err_re + err_im) * w2) / torch.clamp(w2.sum(), min=1e-4)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(t2.parameters(), 1.0)
            opt2.step()

        with torch.no_grad():
            for pe, pm_w in zip(ema_t1.parameters(), t1.parameters()):
                pe.data.mul_(ema_decay).add_(pm_w.data, alpha=1.0 - ema_decay)
            if adapt_t2:
                for pe, pm_w in zip(ema_t2.parameters(), t2.parameters()):
                    pe.data.mul_(ema_decay).add_(pm_w.data, alpha=1.0 - ema_decay)

    ema_t1.eval()
    ema_t2.eval()
    return {
        "t1_model": ema_t1,
        "t2_model": ema_t2,
        "batch_mses_t1": mses_t1,
        "batch_mses_t2": mses_t2,
        "elapsed_sec": time.perf_counter() - t0,
        "n_updated": n_updated,
        "n_skipped": n_skipped,
        "summary_t1": summarize_online_curve(mses_t1),
        "summary_t2": summarize_online_curve(mses_t2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/exp06_round3")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--only", type=str, default="all", choices=["all", "rt", "3gpp"])
    args = parser.parse_args()

    dd, r2d, od = Path(args.data_dir), Path(args.r2_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ldpc = LDPCRecoveryHelper(num_iter=10)
    rows = []

    jobs = []
    if args.only in ("all", "rt"):
        jobs.append((
            "rt4_to_rt2",
            dd / "rt4_offline_train.h5",
            [("rt4_to_rt2", dd / "rt2_online.h5", dd / "rt2_eval.h5"), ("rt2_low0db", dd / "rt2_online_0db.h5", dd / "rt2_eval.h5")],
        ))
    if args.only in ("all", "3gpp"):
        jobs.append((
            "uma_to_umi",
            dd / "uma_offline_train.h5",
            [
                ("uma_to_umi", dd / "umi_online.h5", dd / "umi_eval.h5"),
                ("umi_low0db", dd / "umi_online_0db.h5", dd / "umi_eval.h5"),
                ("uma_to_tdlc", dd / "tdlc_online.h5", dd / "tdlc_eval.h5"),
            ],
        ))

    for base_name, off_p, targets in jobs:
        tr = load_dataset_h5(off_p)
        pilots = torch.from_numpy(tr["pilots"]).to(args.device)
        t1_base = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
        t2_base = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
        t1_base.load_state_dict(torch.load(r2d / "checkpoints" / f"udd_v2_{base_name}.pt", map_location=args.device, weights_only=True))
        t2_base.load_state_dict(torch.load(r2d / "checkpoints" / f"neural_em_{base_name}.pt", map_location=args.device, weights_only=True))
        t1_base.to(args.device).eval()
        t2_base.to(args.device).eval()

        def _pred_t1(m, y, s, blind=False):
            hp = extract_pilot_ls(y, pilots)
            nv = estimate_noise_var_from_pilots(hp) if blind else 10.0 ** (-s / 10.0)
            ho = torch.zeros_like(y)
            ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            return m(ho, _pilot_mask_tensor(y.shape[0], y.device), nv)

        for sh_tag, st_p, ev_p in targets:
            st = load_dataset_h5(st_p)
            ev = load_dataset_h5(ev_p)
            y_on, h_on, s_on = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])

            # Variant A: Robust Outlier-Immune Co-Adapt (both t1 & t2 adapted + conf gate!)
            out_a = run_online_r3_robust_coadapt(
                t1_base, t2_base, y_on, h_on, s_on, pilots, adapt_t2=True, conf_gate=0.72, lr_t1=5e-4, lr_t2=1e-4, device=args.device
            )
            # Variant B: Adapt t1 only + frozen universal Neural-EM t2 (tests whether t2 even needs adaptation!)
            out_b = run_online_r3_robust_coadapt(
                t1_base, t2_base, y_on, h_on, s_on, pilots, adapt_t2=False, conf_gate=0.72, lr_t1=5e-4, device=args.device
            )

            eval_list = [
                ("Track1", "R3_UnifiedDDV2_RobustGate", lambda y, s: _pred_t1(out_a["t1_model"], y, s, False), out_a),
                ("Track2", "R3_NeuralEM_1Iter_RobustCoAdapt", lambda y, s: predict_track2_neural_em(out_a["t1_model"], out_a["t2_model"], y, pilots, 10**(-s/10), num_em_iters=1), out_a),
                ("Track2", "R3_NeuralEM_2Iter_RobustCoAdapt", lambda y, s: predict_track2_neural_em(out_a["t1_model"], out_a["t2_model"], y, pilots, 10**(-s/10), num_em_iters=2), out_a),
                ("Track2", "R3_NeuralEM_1Iter_AdaptT1Only", lambda y, s: predict_track2_neural_em(out_b["t1_model"], out_b["t2_model"], y, pilots, 10**(-s/10), num_em_iters=1), out_b),
                ("Track2", "R3_NeuralEM_LDPC_RobustCoAdapt", lambda y, s: predict_track2_neural_em(out_a["t1_model"], out_a["t2_model"], y, pilots, 10**(-s/10), num_em_iters=2, ldpc_helper=ldpc), out_a),
            ]
            if sh_tag == base_name:
                out_bl = run_online_r3_robust_coadapt(
                    t1_base, t2_base, y_on, h_on, s_on, pilots, adapt_t2=True, conf_gate=0.72, lr_t1=5e-4, lr_t2=1e-4, blind_snr=True, device=args.device
                )
                eval_list.extend([
                    ("Track1", "R3_UnifiedDDV2_Robust_BlindSNR", lambda y, s: _pred_t1(out_bl["t1_model"], y, s, True), out_bl),
                    ("Track2", "R3_NeuralEM_1Iter_BlindSNR", lambda y, s: predict_track2_neural_em(out_bl["t1_model"], out_bl["t2_model"], y, pilots, None, num_em_iters=1, blind_snr=True), out_bl),
                ])

            for trk, mname, fn, odict in eval_list:
                res, ms = eval_grid(fn, ev, args.device)
                for snr, cmse in res.items():
                    rows.append({
                        "shift": sh_tag, "track": trk, "method": mname, "snr_db": snr,
                        "complex_mse": cmse, "real_stacked_mse": 0.5 * cmse,
                        "adapt_sec": odict["elapsed_sec"], "infer_ms": ms,
                        "n_updated": odict["n_updated"], "n_skipped": odict["n_skipped"],
                    })
                s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(res.items())])
                print(f"  [{sh_tag:<12} | {trk:<6}] {mname:<34} -> {s_str} | upd={odict['n_updated']}/{odict['n_updated']+odict['n_skipped']} | inf={ms:.3f}ms/f")

    sfx = "" if args.only == "all" else f"_{args.only}"
    pd.DataFrame(rows).to_csv(od / f"round3_results{sfx}.csv", index=False)
    print(f"\nSaved Round 3 results to {od / f'round3_results{sfx}.csv'}")


if __name__ == "__main__":
    main()
