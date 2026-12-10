"""Paper Supplementary Experiments E4 (Reliability), E5 (Efficiency), E8 (Continual), E9 (Generalization).

All experiments use the SINGLE FROZEN final FastAutoGate v2 method with FIXED num_em_iters=2.
Supports --parts e4,e5,e8,e9 so parts can be executed in parallel across GPUs.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import (
    apply_joint_lmmse_batched,
    extract_pilot_ls,
    fit_oracle_joint_cov,
    ls_bilinear_estimate,
)
from channel_adapt.data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, apply_awgn_np, load_dataset_h5
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.neural_models import ChannelMAEReplica
from channel_adapt.online_trainers import _pilot_mask_tensor, run_online_channelmae
from channel_adapt.qam_and_simo import (
    ChannelMAESIMOReplica,
    FullFrameNeuralEMSIMO,
    UnifiedDDNetV2SIMO,
    extract_pilot_ls_simo,
    generate_qam_frames_np,
    qam_soft_posterior,
)
from channel_adapt.round2_models import (
    FullFrameNeuralEMNet,
    UnifiedDDNetV2,
    pretrain_unified_v2_and_neural_em,
)

FIXED_EM_ITERS = 2


@torch.no_grad()
def eval_grid_generic(predict_fn, h_all_np, y_all_np, snr_all_np, device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all = torch.from_numpy(h_all_np)
    y_all = torch.from_numpy(y_all_np)
    res: Dict[float, float] = {}
    for snr in sorted(np.unique(snr_all_np).tolist()):
        idx = np.where(snr_all_np == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            mses.append(float(complex_mse_torch(h_all[bidx].to(dev), predict_fn(y_all[bidx].to(dev), float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def _pred_t1(m, y, s, pilots):
    hp = extract_pilot_ls(y, pilots)
    ho = torch.zeros_like(y)
    ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
    ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
    return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))


def _pred_t1_simo(m, y, s, pilots):
    hp = extract_pilot_ls_simo(y, pilots)
    ho = torch.zeros_like(y)
    ho[:, :, PILOT_SYM_INDICES[0], :] = hp[:, :, 0, :]
    ho[:, :, PILOT_SYM_INDICES[1], :] = hp[:, :, 1, :]
    return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))


def load_base_models(base_name: str, data_dir: Path, r2_dir: Path, device: str):
    off_f = "rt4_offline_train.h5" if base_name == "rt4_to_rt2" else "uma_offline_train.h5"
    tr = load_dataset_h5(data_dir / off_f)
    pilots = torch.from_numpy(tr["pilots"]).to(device)
    off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))
    t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
    t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
    t1_b.load_state_dict(torch.load(r2_dir / "checkpoints" / f"udd_v2_{base_name}.pt", map_location=device, weights_only=True))
    t2_b.load_state_dict(torch.load(r2_dir / "checkpoints" / f"neural_em_{base_name}.pt", map_location=device, weights_only=True))
    t1_b.to(device).eval()
    t2_b.to(device).eval()
    return pilots, off_stats, t1_b, t2_b, tr["pilots"]


# ---------------------------------------------------------------------------
# E4: Reliable Adaptation (Fig 10-12)
# ---------------------------------------------------------------------------
def run_e4(dd: Path, r2d: Path, od: Path, device: str):
    print("\n" + "=" * 98)
    print(f"[E4 RELIABLE ADAPTATION] Part A: Low-SNR Protection (0/5 dB) | Part B: T2 Policy & Compute Separation")
    print("=" * 98)

    rows_4a, rows_4b = [], []
    cache = {}
    for b in ["rt4_to_rt2", "uma_to_umi"]:
        cache[b] = load_base_models(b, dd, r2d, device)

    # Part 4A: 0 dB and 5 dB online streams (Frozen vs Ungated vs ConfGateOnly vs FullReliable)
    low_cases = [
        ("rt4_to_rt2", "rt2_0db_online", "rt2_online_0db.h5", "rt2_eval.h5"),
        ("rt4_to_rt2", "rt2_5db_online", "rt2_online_5db.h5", "rt2_eval.h5"),
        ("uma_to_umi", "umi_0db_online", "umi_online_0db.h5", "umi_eval.h5"),
        ("uma_to_umi", "umi_5db_online", "umi_online_5db.h5", "umi_eval.h5"),
    ]
    for base_name, tag, on_f, ev_f in low_cases:
        pilots, off_stats, t1_b, t2_b, _ = cache[base_name]
        st = load_dataset_h5(dd / on_f)
        ev = load_dataset_h5(dd / ev_f)
        yo, ho, so = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])

        # Frozen
        r1_f = eval_grid_generic(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev["h"], ev["y"], ev["snr_db"], device)
        r2_f = eval_grid_generic(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev["h"], ev["y"], ev["snr_db"], device)
        for trk, rdict in [("T1", r1_f), ("T2", r2_f)]:
            for snr, v in rdict.items():
                rows_4a.append({"case": tag, "method": "Frozen", "estimator": trk, "snr_db": snr, "complex_mse": v, "n_t1_upd": 0, "n_t2_upd": 0, "n_conf_skip": 0})
        print(f"  [E4A {tag:<14}] Frozen            | T1 5/15/20: {r1_f[5]:.5f}/{r1_f[15]:.5f}/{r1_f[20]:.5f} | T2 5/15/20: {r2_f[5]:.5f}/{r2_f[15]:.5f}/{r2_f[20]:.5f}")

        cfgs_4a = [
            ("Ungated_NoProtect", FastAutoGateConfig(conf_gate=0.0, t2_conf_gate=0.0, disable_outlier_gate=True, t2_policy="always", online_em_iters=FIXED_EM_ITERS, device=device)),
            ("ConfGate_NoOutlier", FastAutoGateConfig(conf_gate=0.68, t2_conf_gate=0.86, disable_outlier_gate=True, t2_policy="auto_drift", online_em_iters=FIXED_EM_ITERS, device=device)),
            ("Full_FastAutoGate", FastAutoGateConfig(conf_gate=0.68, t2_conf_gate=0.86, disable_outlier_gate=False, t2_policy="auto_drift", online_em_iters=FIXED_EM_ITERS, device=device)),
        ]
        for mname, cfg in cfgs_4a:
            torch.manual_seed(42)
            np.random.seed(42)
            out = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg)
            m1, m2 = out["t1_model"], out["t2_model"]
            r1 = eval_grid_generic(lambda y, s: _pred_t1(m1, y, s, pilots), ev["h"], ev["y"], ev["snr_db"], device)
            r2 = eval_grid_generic(lambda y, s: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev["h"], ev["y"], ev["snr_db"], device)
            for trk, rdict in [("T1", r1), ("T2", r2)]:
                for snr, v in rdict.items():
                    rows_4a.append({"case": tag, "method": mname, "estimator": trk, "snr_db": snr, "complex_mse": v, "n_t1_upd": out["n_t1_upd"], "n_t2_upd": out["n_t2_upd"], "n_conf_skip": out["n_conf_skip"]})
            print(f"  [E4A {tag:<14}] {mname:<17} | T1 5/15/20: {r1[5]:.5f}/{r1[15]:.5f}/{r1[20]:.5f} | T2 5/15/20: {r2[5]:.5f}/{r2[15]:.5f}/{r2[20]:.5f} (n1={out['n_t1_upd']},n2={out['n_t2_upd']},skip={out['n_conf_skip']})")

    # Part 4B: Model Update Policy (AlwaysFreeze vs AlwaysUpdate vs AutoDrift) with BOTH 1-iter & 2-iter cleanly decoupled!
    print("\n--- [E4B] T2 Update Policy Comparison (AlwaysFreeze vs AlwaysUpdate vs AutoDrift) @ FIXED 1-iter & 2-iter ---")
    pol_cases = [
        ("rt4_to_rt2", "rt4_to_rt2", "rt2_online.h5", "rt2_eval.h5"),
        ("uma_to_umi", "uma_to_umi", "umi_online.h5", "umi_eval.h5"),
        ("uma_to_umi", "uma_to_tdlc", "tdlc_online.h5", "tdlc_eval.h5"),
        ("uma_to_umi", "umi_5db_online", "umi_online_5db.h5", "umi_eval.h5"),
    ]
    for base_name, tag, on_f, ev_f in pol_cases:
        pilots, off_stats, t1_b, t2_b, _ = cache[base_name]
        st = load_dataset_h5(dd / on_f)
        ev = load_dataset_h5(dd / ev_f)
        yo, ho, so = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])

        for pname, pol, t2cg in [
            ("Always_Freeze_T2", "never", 0.86),
            ("Always_Update_T2", "always", 0.0),
            ("AutoDrift_T2", "auto_drift", 0.86),
        ]:
            torch.manual_seed(42)
            np.random.seed(42)
            cfg = FastAutoGateConfig(t2_policy=pol, t2_conf_gate=t2cg, online_em_iters=FIXED_EM_ITERS, device=device)
            out = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg)
            m1, m2 = out["t1_model"], out["t2_model"]
            for n_em in [1, 2]:
                r2 = eval_grid_generic(lambda y, s, k=n_em: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=k), ev["h"], ev["y"], ev["snr_db"], device)
                for snr, v in r2.items():
                    rows_4b.append({
                        "case": tag, "policy": pname, "eval_em_iters": n_em, "snr_db": snr, "complex_mse": v,
                        "n_t2_upd": out["n_t2_upd"], "t2_triggered": out["t2_triggered"], "rho_shift": out["final_rho_shift"],
                    })
                if n_em == 2:
                    print(f"  [E4B {tag:<14}] {pname:<17} (em=2) -> 5dB:{r2[5]:.5f} | 10dB:{r2[10]:.5f} | 15dB:{r2[15]:.5f} | 20dB:{r2[20]:.5f} (n2={out['n_t2_upd']}, rho={out['final_rho_shift']:.3f})")

    pd.DataFrame(rows_4a).to_csv(od / "e4a_low_snr_reliability.csv", index=False)
    pd.DataFrame(rows_4b).to_csv(od / "e4b_t2_policy_ablation.csv", index=False)


# ---------------------------------------------------------------------------
# E5: Efficiency (Data Efficiency + Full Compute/Memory/Latency Accounting)
# ---------------------------------------------------------------------------
def run_e5(dd: Path, repd: Path, r2d: Path, od: Path, device: str):
    print("\n" + "=" * 98)
    print("[E5 EFFICIENCY] Online Data Efficiency + Single-Frame vs Batched Latency + Peak VRAM Accounting")
    print("=" * 98)
    dev = torch.device(device)

    eff_rows = []
    for sh_tag, on_f, ev_f in [("rt4_to_rt2", "rt2_online.h5", "rt2_eval.h5"), ("uma_to_umi", "umi_online.h5", "umi_eval.h5")]:
        pilots, off_stats, t1_b, t2_b, _ = load_base_models(sh_tag, dd, r2d, device)
        cmae_b = ChannelMAEReplica()
        cmae_b.load_state_dict(torch.load(repd / "checkpoints" / f"channelmae_{sh_tag}.pt", map_location=dev, weights_only=True))
        cmae_b.to(dev).eval()
        st = load_dataset_h5(dd / on_f)
        ev = load_dataset_h5(dd / ev_f)

        for n_tti in [32, 128, 512, 2048, 10000]:
            yo = torch.from_numpy(st["y"][:n_tti])
            ho = torch.from_numpy(st["h"][:n_tti])
            xo = torch.from_numpy(st["x"][:n_tti])
            so = torch.from_numpy(st["snr_db"][:n_tti])

            torch.manual_seed(42); np.random.seed(42)
            o_cm = run_online_channelmae(cmae_b, yo, ho, xo, so, pilots, device=device)
            r_cm = eval_grid_generic(lambda y, s: o_cm["model"].main_branch(extract_pilot_ls(y, pilots)), ev["h"], ev["y"], ev["snr_db"], device)

            torch.manual_seed(42); np.random.seed(42)
            cfg = FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, device=device)
            o_fg = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg)
            r_t1 = eval_grid_generic(lambda y, s: _pred_t1(o_fg["t1_model"], y, s, pilots), ev["h"], ev["y"], ev["snr_db"], device)
            r_t2 = eval_grid_generic(lambda y, s: predict_track2_general(o_fg["t1_model"], o_fg["t2_model"], y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev["h"], ev["y"], ev["snr_db"], device)

            for mname, rdict, sec, n1, n2 in [
                ("ChannelMAE_TTT", r_cm, o_cm["elapsed_sec"], n_tti // 32, 0),
                ("Ours_T1", r_t1, o_fg["elapsed_sec"], o_fg["n_t1_upd"], 0),
                ("Ours_T2", r_t2, o_fg["elapsed_sec"], o_fg["n_t1_upd"], o_fg["n_t2_upd"]),
            ]:
                eff_rows.append({
                    "shift": sh_tag, "n_tti": n_tti, "method": mname,
                    "mse_10db": rdict[10.0], "mse_15db": rdict[15.0], "mse_20db": rdict[20.0],
                    "adapt_sec": sec, "n_t1_upd": n1, "n_t2_upd": n2,
                })
            print(f"  [E5 DataEff {sh_tag:<10} N={n_tti:5d}] CMAE 15/20:{r_cm[15]:.5f}/{r_cm[20]:.5f} ({o_cm['elapsed_sec']:.1f}s) | T1:{r_t1[15]:.5f}/{r_t1[20]:.5f} | T2:{r_t2[15]:.5f}/{r_t2[20]:.5f} ({o_fg['elapsed_sec']:.1f}s)")

    pd.DataFrame(eff_rows).to_csv(od / "e5_data_efficiency.csv", index=False)

    # Full Resource & Latency Profiling (Batch B=256 vs True Single-Frame B=1 + Peak VRAM!)
    pilots, off_stats, t1_b, t2_b, _ = load_base_models("uma_to_umi", dd, r2d, device)
    cmae_b = ChannelMAEReplica()
    cmae_b.load_state_dict(torch.load(repd / "checkpoints/channelmae_uma_to_umi.pt", map_location=dev, weights_only=True))
    cmae_b.to(dev).eval()
    st = load_dataset_h5(dd / "umi_online.h5")
    ev = load_dataset_h5(dd / "umi_eval.h5")
    y_b256 = torch.from_numpy(ev["y"][:256]).to(dev)
    y_b1 = torch.from_numpy(ev["y"][:1]).to(dev)

    def bench_latency(fn, y_in, n_warm=20, n_rep=200):
        with torch.no_grad():
            for _ in range(n_warm):
                fn(y_in)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn(y_in)
            torch.cuda.synchronize()
            return 1000.0 * (time.perf_counter() - t0) / (n_rep * y_in.shape[0])

    # Measure Peak VRAM during 10k-TTI online adaptation (UMa->UMi where t2 triggers!)
    torch.cuda.reset_peak_memory_stats(dev)
    o_cm_v = run_online_channelmae(cmae_b, torch.from_numpy(st["y"][:2048]), torch.from_numpy(st["h"][:2048]), torch.from_numpy(st["x"][:2048]), torch.from_numpy(st["snr_db"][:2048]), pilots, device=device)
    vram_cm_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

    torch.cuda.reset_peak_memory_stats(dev)
    o_fg_v = run_online_fast_autogate(t1_b, t2_b, torch.from_numpy(st["y"][:2048]), torch.from_numpy(st["h"][:2048]), torch.from_numpy(st["snr_db"][:2048]), pilots, off_stats, FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, device=device))
    vram_fg_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

    p_cm = sum(p.numel() for p in cmae_b.parameters())
    p_t1 = sum(p.numel() for p in t1_b.parameters())
    p_t2 = sum(p.numel() for p in t2_b.parameters())

    # Exact replay buffer size for 256 frames (Y, R, H_t2: 3 complex64 [256,14,72] + conf, inl: 2 float32 [256,14,72])
    buf_mb = (3 * 8 + 2 * 4) * 256 * 14 * 72 / (1024 ** 2)

    lat_rows = []
    for name, params_tot, params_online, buf_m, vram_m, fn in [
        ("LS_Bilinear", 0, 0, 0.0, 0.0, lambda y: ls_bilinear_estimate(y, pilots)),
        ("ChannelMAE_TTT", p_cm, 105216, 0.25, vram_cm_mb, lambda y: cmae_b.main_branch(extract_pilot_ls(y, pilots))),
        ("Ours_T1_UnifiedDDV2", p_t1, p_t1, buf_mb, vram_fg_mb, lambda y: _pred_t1(t1_b, y, 15.0, pilots)),
        ("Ours_T2_NeuralEM_1Iter", p_t1 + p_t2, p_t1 + p_t2, buf_mb, vram_fg_mb, lambda y: predict_track2_general(t1_b, t2_b, y, pilots, 0.0316, qam_order=4, num_em_iters=1)),
        ("Ours_T2_NeuralEM_2Iter", p_t1 + p_t2, p_t1 + p_t2, buf_mb, vram_fg_mb, lambda y: predict_track2_general(t1_b, t2_b, y, pilots, 0.0316, qam_order=4, num_em_iters=2)),
    ]:
        lat_b256 = bench_latency(fn, y_b256, n_warm=15, n_rep=100)
        lat_b1 = bench_latency(fn, y_b1, n_warm=15, n_rep=200)
        lat_rows.append({
            "method": name, "total_params": params_tot, "online_trainable_params": params_online,
            "replay_buffer_mb": round(buf_m, 2), "peak_vram_mb": round(vram_m, 1),
            "batched_b256_ms_per_frame": round(lat_b256, 4), "single_frame_b1_ms": round(lat_b1, 3),
        })
        print(f"  [E5 Cost] {name:<23} | params={params_tot:7,d} | buf={buf_m:4.2f}MB | VRAM={vram_m:5.1f}MB | B=256:{lat_b256:.4f}ms/f | B=1:{lat_b1:.3f}ms")

    pd.DataFrame(lat_rows).to_csv(od / "e5_system_cost.csv", index=False)


# ---------------------------------------------------------------------------
# E8: Continual Multi-City Adaptation (RT0 -> RT3 -> RT1 -> RT4 -> RT2, Fig 15)
# ---------------------------------------------------------------------------
def run_e8(dd: Path, stress_dir: Path, od: Path, device: str):
    print("\n" + "=" * 98)
    print(f"[E8 CONTINUAL ADAPTATION] RT0 -> RT3 -> RT1 -> RT4 -> RT2 (15 dB, 16,000 TTIs, FIXED em={FIXED_EM_ITERS})")
    print("=" * 98)
    dev = torch.device(device)

    tr0 = load_dataset_h5(dd / "rt0_offline_train.h5")
    cont = load_dataset_h5(dd / "continual_rt_stream.h5")
    pilots = torch.from_numpy(tr0["pilots"]).to(dev)
    off_stats = compute_offline_pilot_stats(torch.from_numpy(tr0["h"][:4000]))

    ckpt_dir = od / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p_t1 = ckpt_dir / "udd_v2_rt0.pt"
    p_t2 = ckpt_dir / "neural_em_rt0.pt"

    t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
    t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)

    if p_t1.exists() and p_t2.exists():
        t1_b.load_state_dict(torch.load(p_t1, map_location=dev, weights_only=True))
        t2_b.load_state_dict(torch.load(p_t2, map_location=dev, weights_only=True))
        t1_b.to(dev).eval(); t2_b.to(dev).eval()
    else:
        print("  Pretraining UnifiedDDNetV2 & FullFrameNeuralEMNet on RT0 offline dataset...")
        n_tot = tr0["h"].shape[0]
        nv = n_tot // 10
        pretrain_unified_v2_and_neural_em(
            t1_b, t2_b,
            torch.from_numpy(tr0["h"][:-nv]), torch.from_numpy(tr0["y"][:-nv]),
            torch.from_numpy(tr0["x"][:-nv]), torch.from_numpy(tr0["snr_db"][:-nv]),
            pilots,
            torch.from_numpy(tr0["h"][-nv:]), torch.from_numpy(tr0["y"][-nv:]),
            torch.from_numpy(tr0["snr_db"][-nv:]),
            epochs_t1=60, epochs_t2=35, batch_size=128, device=device,
        )
        torch.save(t1_b.state_dict(), p_t1)
        torch.save(t2_b.state_dict(), p_t2)

    cmae_b = ChannelMAEReplica()
    cmae_b.load_state_dict(torch.load(stress_dir / "checkpoints/channelmae_rt0.pt", map_location=dev, weights_only=True))
    cmae_b.to(dev).eval()

    yo = torch.from_numpy(cont["y"])
    ho = torch.from_numpy(cont["h"])
    xo = torch.from_numpy(cont["x"])
    so = torch.from_numpy(cont["snr_db"])

    # 1. ChannelMAE-TTT
    torch.manual_seed(42); np.random.seed(42)
    o_cm = run_online_channelmae(cmae_b, yo, ho, xo, so, pilots, device=device)

    # 2. Frozen T1 & T2
    f_t1, f_t2 = [], []
    with torch.no_grad():
        for st in range(0, yo.shape[0], 32):
            yb, hb, sb = yo[st:st+32].to(dev), ho[st:st+32].to(dev), so[st:st+32].to(dev)
            nv = torch.pow(10.0, -sb / 10.0)
            hp = extract_pilot_ls(yb, pilots)
            ho_m = torch.zeros_like(yb)
            ho_m[:, 3, :], ho_m[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            h1 = t1_b(ho_m, _pilot_mask_tensor(yb.shape[0], dev), nv)
            h2 = predict_track2_general(t1_b, t2_b, yb, pilots, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS)
            f_t1.append(float(complex_mse_torch(hb, h1).item()))
            f_t2.append(float(complex_mse_torch(hb, h2).item()))

    # 3. Ours (FastAutoGate v2)
    torch.manual_seed(42); np.random.seed(42)
    cfg_cont = FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, warmup_full_batches=64, steady_stride=2, device=device)
    o_fg = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg_cont)

    curves = {
        "ChannelMAE_TTT": o_cm["batch_mses"],
        "Frozen_T1": f_t1,
        "Frozen_T2": f_t2,
        "Ours_T1": o_fg["batch_mses_t1"],
        "Ours_T2": o_fg["batch_mses_t2"],
    }
    n_b = len(f_t1)
    seg = n_b // 4
    rows = []
    for name, arr in curves.items():
        c1, c2, c3, c4 = [float(np.mean(arr[k*seg:(k+1)*seg])) for k in range(4)]
        ov = float(np.mean(arr))
        rows.append({"method": name, "rt3_mse": c1, "rt1_mse": c2, "rt4_mse": c3, "rt2_mse": c4, "overall_mse": ov})
        print(f"  [E8 Continual] {name:<16} -> RT3:{c1:.5f} | RT1:{c2:.5f} | RT4:{c3:.5f} | RT2:{c4:.5f} | Overall:{ov:.5f}")

    pd.DataFrame(rows).to_csv(od / "e8_continual_summary.csv", index=False)
    with open(od / "e8_continual_curves.json", "w") as f:
        json.dump(curves, f)


# ---------------------------------------------------------------------------
# E9: Generalization (16-QAM, 64-QAM, SIMO-4 WITH Frozen Controls!)
# ---------------------------------------------------------------------------
def run_e9(dd: Path, repd: Path, r2d: Path, g_dir: Path, od: Path, device: str):
    print("\n" + "=" * 98)
    print(f"[E9 GENERALIZATION] 16-QAM, 64-QAM, & SIMO-4 with Frozen Controls (FIXED em={FIXED_EM_ITERS})")
    print("=" * 98)
    dev = torch.device(device)

    # --- E9-A: 16-QAM & 64-QAM ---
    qam_rows = []
    for sh_tag, on_f, ev_f in [("rt4_to_rt2", "rt2_online.h5", "rt2_eval.h5"), ("uma_to_umi", "umi_online.h5", "umi_eval.h5")]:
        pilots, off_stats, t1_b, t2_b, pilots_np = load_base_models(sh_tag, dd, r2d, device)
        cmae_b = ChannelMAEReplica()
        cmae_b.load_state_dict(torch.load(repd / "checkpoints" / f"channelmae_{sh_tag}.pt", map_location=dev, weights_only=True))
        cmae_b.to(dev).eval()
        on = load_dataset_h5(dd / on_f)
        ev = load_dataset_h5(dd / ev_f)
        r_hp_on, r_pp_on = fit_oracle_joint_cov(torch.from_numpy(on["h"]).to(dev))

        for qm, on_snrs, eval_snrs in [(16, [15.0, 20.0], [5.0, 10.0, 15.0, 20.0]), (64, [20.0, 25.0], [10.0, 15.0, 20.0, 25.0])]:
            rng = np.random.default_rng(1000 + qm)
            n_on = on["h"].shape[0]
            s_on_np = rng.choice(np.asarray(on_snrs, dtype=np.float32), size=n_on)
            x_on_np = generate_qam_frames_np(n_on, pilots_np, qam_order=qm, seed=200 + qm)
            y_on_np = apply_awgn_np(on["h"], x_on_np, s_on_np, seed=300 + qm)

            base_h_ev = ev["h"][:1500]
            hl, yl, sl = [], [], []
            for idx_s, sv in enumerate(eval_snrs):
                xe = generate_qam_frames_np(len(base_h_ev), pilots_np, qam_order=qm, seed=400 + qm * 10 + idx_s)
                se = np.full((len(base_h_ev),), float(sv), dtype=np.float32)
                hl.append(base_h_ev); yl.append(apply_awgn_np(base_h_ev, xe, se, seed=500 + qm * 10 + idx_s)); sl.append(se)
            h_ev, y_ev, s_ev = np.concatenate(hl, 0), np.concatenate(yl, 0), np.concatenate(sl, 0)

            # Frozen controls + Oracle
            r_or = eval_grid_generic(lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), r_hp_on, r_pp_on, 10**(-s/10)), h_ev, y_ev, s_ev, device)
            r_cm_f = eval_grid_generic(lambda y, s: cmae_b.main_branch(extract_pilot_ls(y, pilots)), h_ev, y_ev, s_ev, device)
            r_t1_f = eval_grid_generic(lambda y, s: _pred_t1(t1_b, y, s, pilots), h_ev, y_ev, s_ev, device)
            r_t2_f = eval_grid_generic(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=qm, num_em_iters=FIXED_EM_ITERS), h_ev, y_ev, s_ev, device)

            # Online FastAutoGate v2
            torch.manual_seed(42); np.random.seed(42)
            cfg = FastAutoGateConfig(qam_order=qm, online_em_iters=FIXED_EM_ITERS, device=device)
            o_fg = run_online_fast_autogate(t1_b, t2_b, torch.from_numpy(y_on_np), torch.from_numpy(on["h"]), torch.from_numpy(s_on_np), pilots, off_stats, cfg)
            r_t1_o = eval_grid_generic(lambda y, s: _pred_t1(o_fg["t1_model"], y, s, pilots), h_ev, y_ev, s_ev, device)
            r_t2_o = eval_grid_generic(lambda y, s: predict_track2_general(o_fg["t1_model"], o_fg["t2_model"], y, pilots, 10**(-s/10), qam_order=qm, num_em_iters=FIXED_EM_ITERS), h_ev, y_ev, s_ev, device)

            for mname, trk, rdict in [
                ("JointOracleLMMSE", "Oracle", r_or),
                ("ChannelMAE_Frozen", "Track1", r_cm_f),
                ("Ours_T1_Frozen", "Track1", r_t1_f),
                ("Ours_T1_Online", "Track1", r_t1_o),
                ("Ours_T2_Frozen", "Track2", r_t2_f),
                ("Ours_T2_Online", "Track2", r_t2_o),
            ]:
                for snr, v in rdict.items():
                    qam_rows.append({"shift": sh_tag, "qam_order": qm, "track": trk, "method": mname, "snr_db": snr, "complex_mse": v})
            s_hi = eval_snrs[-1]
            print(f"  [E9 {sh_tag:<10} {qm:2d}-QAM @{int(s_hi)}dB] Oracle:{r_or[s_hi]:.5f} | T1 Fro->On:{r_t1_f[s_hi]:.5f}->{r_t1_o[s_hi]:.5f} | T2 Fro->On:{r_t2_f[s_hi]:.5f}->{r_t2_o[s_hi]:.5f}")

    pd.DataFrame(qam_rows).to_csv(od / "e9a_qam_with_frozen.csv", index=False)

    # --- E9-B: SIMO-4 (Nr=4) ---
    simo_h5 = dd / "simo4_uma_umi.h5"
    with h5py.File(simo_h5, "r") as hf:
        h_tr, h_on, y_on, s_on = hf["h_tr"][:], hf["h_on"][:], hf["y_on"][:], hf["s_on"][:]
        h_ev, y_ev, s_ev = hf["h_ev"][:], hf["y_ev"][:], hf["s_ev"][:]
    from channel_adapt.data_gen import generate_fixed_pilots
    pilots_s = torch.from_numpy(generate_fixed_pilots(0)).to(dev)
    off_s = compute_offline_pilot_stats(torch.from_numpy(h_tr[:4000]))

    cmae_s = ChannelMAESIMOReplica(num_rx_ant=4, hidden_size=24, kernel_size=5).to(dev)
    t1_s = UnifiedDDNetV2SIMO(num_rx_ant=4, channels=48, num_blocks=5, snr_dim=36).to(dev)
    t2_s = FullFrameNeuralEMSIMO(num_rx_ant=4, channels=48, num_blocks=5, snr_dim=36).to(dev)
    cmae_s.load_state_dict(torch.load(g_dir / "checkpoints/simo_cmae.pt", map_location=dev, weights_only=True))
    t1_s.load_state_dict(torch.load(g_dir / "checkpoints/simo_t1.pt", map_location=dev, weights_only=True))
    t2_s.load_state_dict(torch.load(g_dir / "checkpoints/simo_t2.pt", map_location=dev, weights_only=True))
    cmae_s.eval(); t1_s.eval(); t2_s.eval()

    r_s_t1_f = eval_grid_generic(lambda y, s: _pred_t1_simo(t1_s, y, s, pilots_s), h_ev, y_ev, s_ev, device, batch_size=128)
    r_s_t2_f = eval_grid_generic(lambda y, s: predict_track2_general(t1_s, t2_s, y, pilots_s, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), h_ev, y_ev, s_ev, device, batch_size=128)

    torch.manual_seed(42); np.random.seed(42)
    o_s = run_online_fast_autogate(t1_s, t2_s, torch.from_numpy(y_on), torch.from_numpy(h_on), torch.from_numpy(s_on), pilots_s, off_s, FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, device=device))
    r_s_t1_o = eval_grid_generic(lambda y, s: _pred_t1_simo(o_s["t1_model"], y, s, pilots_s), h_ev, y_ev, s_ev, device, batch_size=128)
    r_s_t2_o = eval_grid_generic(lambda y, s: predict_track2_general(o_s["t1_model"], o_s["t2_model"], y, pilots_s, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), h_ev, y_ev, s_ev, device, batch_size=128)

    simo_rows = []
    for mname, trk, rdict in [
        ("SIMO4_T1_Frozen", "Track1", r_s_t1_f),
        ("SIMO4_T1_Online", "Track1", r_s_t1_o),
        ("SIMO4_T2_Frozen", "Track2", r_s_t2_f),
        ("SIMO4_T2_Online", "Track2", r_s_t2_o),
    ]:
        for snr, v in rdict.items():
            simo_rows.append({"scenario": "simo4_uma_to_umi", "track": trk, "method": mname, "snr_db": snr, "complex_mse": v, "adapt_sec": 0.0 if "Frozen" in mname else o_s["elapsed_sec"]})
        s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(rdict.items())])
        print(f"  [E9 SIMO-4] {mname:<16} -> {s_str}")
    pd.DataFrame(simo_rows).to_csv(od / "e9b_simo4_with_frozen.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=str, default="e4,e5,e8,e9")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--stress-dir", type=str, default="runs/exp03_stress")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--gen-dir", type=str, default="runs/exp08_09_generalization")
    parser.add_argument("--out-dir", type=str, default="runs/paper_e4_e5_e8_e9")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, repd, sd, r2d, gd, od = Path(args.data_dir), Path(args.repro_dir), Path(args.stress_dir), Path(args.r2_dir), Path(args.gen_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    parts = [p.strip().lower() for p in args.parts.split(",")]
    if "e4" in parts:
        run_e4(dd, r2d, od, args.device)
    if "e5" in parts:
        run_e5(dd, repd, r2d, od, args.device)
    if "e8" in parts:
        run_e8(dd, sd, od, args.device)
    if "e9" in parts:
        run_e9(dd, repd, r2d, gd, od, args.device)
    print(f"\nFinished parts {parts}, saved to {od}")


if __name__ == "__main__":
    main()
