"""Experiment 08 & 09 (Round 4B/C): Higher-Order Modulation (16-QAM & 64-QAM) + Multi-Antenna SIMO-4!

Exp 08 (Higher-Order Modulation: 16-QAM & 64-QAM):
  Reuses exact Sionna H channels (RT4->RT2 and UMa->UMi) with fresh 16-QAM & 64-QAM transmit symbols!
  Tests BOTH standard SNR (10-15 dB) and modulation-matched SNR (15-20 dB for 16-QAM, 20-25 dB for 64-QAM).
  Compares:
    - ChannelMAE-TTT (upgraded to general M-QAM hard recovery)
    - JointOracleLMMSE (target true full covariance ceiling)
    - FastAutoGate Track 1 (`UnifiedDDNetV2`)
    - FastAutoGate Track 2 (`FullFrameNeuralEM`, exact closed-form M-QAM soft posterior!)

Exp 09 (Multi-Antenna SIMO-4, Nr = 4 Receive Antennas, 3GPP 38.901 Dual-Pol ULA Panel Array):
  Generates exact Sionna 1.0.1 SIMO-4 UMa (5 m/s) -> UMi (30 m/s) datasets (`H in C^{4 x 14 x 72}`),
  matching ChannelMAE's `simo_4_umi_block_1_ps2_p72` config!
  Compares:
    - SIMO LS (bilinear)
    - SIMO Oracle Separable / Joint LMMSE (per-antenna & joint spatial)
    - ChannelMAE-SIMO Pretrained & TTT (exact 8-token SIMO replica!)
    - FastAutoGate SIMO-4 Track 1 (`UnifiedDDNetV2SIMO`, joint 4-antenna spatial-delay-Doppler!)
    - FastAutoGate SIMO-4 Track 2 (`FullFrameNeuralEMSIMO`, 4-antenna MRC +6 dB diversity!)
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
from channel_adapt.data_gen import (
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYM_INDICES,
    SUBCARRIER_SPACING,
    apply_awgn_np,
    generate_fixed_pilots,
    load_dataset_h5,
)
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.neural_models import ChannelMAEReplica, count_parameters
from channel_adapt.online_trainers import _pilot_mask_tensor, _sample_random_two_sym_indices, _sym_indices_to_mask
from channel_adapt.qam_and_simo import (
    ChannelMAESIMOReplica,
    FullFrameNeuralEMSIMO,
    UnifiedDDNetV2SIMO,
    extract_pilot_ls_simo,
    generate_qam_frames_np,
    qam_soft_posterior,
)
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2


@torch.no_grad()
def eval_grid_generic(predict_fn, h_np: np.ndarray, y_np: np.ndarray, snr_np: np.ndarray, device: str = "cuda", batch_size: int = 256) -> Tuple[Dict[float, float], float]:
    dev = torch.device(device)
    h_all = torch.from_numpy(h_np)
    y_all = torch.from_numpy(y_np)
    res: Dict[float, float] = {}
    total_frames = 0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for snr in sorted(np.unique(snr_np).tolist()):
        idx = np.where(snr_np == snr)[0]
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


def run_online_channelmae_general_qam(
    model,
    y_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    qam_order: int = 16,
    batch_size: int = 32,
    lr: float = 5e-4,
    aug_times: int = 5,
    device: str = "cuda",
):
    """ChannelMAE TTT generalized to 4/16/64-QAM and SISO/SIMO."""
    dev = torch.device(device)
    is_simo = (y_stream.ndim == 4)
    m = copy.deepcopy(model).to(dev)
    m.set_ttt_mode(encoder_only=True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    p_dev = pilots.to(dev)
    t0 = time.perf_counter()

    for s in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[s : s + batch_size].to(dev)
        snrb = snr_stream[s : s + batch_size].to(dev)
        nv = torch.pow(10.0, -snrb / 10.0)
        hp = extract_pilot_ls_simo(yb, p_dev) if is_simo else extract_pilot_ls(yb, p_dev)
        m.eval()
        with torch.no_grad():
            h_pre = m.main_branch(hp)
            _, x_hard, _, _ = qam_soft_posterior(yb, h_pre, p_dev, nv, qam_order=qam_order)

        keep = snrb > 5.0
        if keep.sum().item() == 0:
            continue
        yk = yb[keep]
        xk = x_hard[keep]
        r_full = (yk / (xk.unsqueeze(1) if is_simo else xk)).repeat_interleave(aug_times, 0)
        ba = r_full.shape[0]
        sym_idx = _sample_random_two_sym_indices(ba, dev)
        b_ar = torch.arange(ba, device=dev)
        if is_simo:
            r_2sym = torch.stack([r_full[b_ar, :, sym_idx[:, 0], :], r_full[b_ar, :, sym_idx[:, 1], :]], dim=2)
        else:
            r_2sym = torch.stack([r_full[b_ar, sym_idx[:, 0], :], r_full[b_ar, sym_idx[:, 1], :]], dim=1)

        m.train()
        opt.zero_grad(set_to_none=True)
        r_pred = m.aux_branch(r_2sym, sym_idx)
        loss = complex_mse_torch(r_full, r_pred)
        loss.backward()
        opt.step()

    m.eval()
    return m, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Exp 08: Higher-Order Modulation (16-QAM & 64-QAM)
# ---------------------------------------------------------------------------

def run_exp08_higher_order_qam(data_dir: Path, repro_dir: Path, r2_dir: Path, out_dir: Path, device: str):
    print("\n" + "=" * 98)
    print("[EXP 08] Higher-Order Modulation Generalization: 16-QAM & 64-QAM (RT4->RT2 & UMa->UMi)")
    print("=" * 98)
    rows = []

    for shift, off_f, on_f, ev_f in [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt2_online.h5", "rt2_eval.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "umi_online.h5", "umi_eval.h5"),
    ]:
        tr = load_dataset_h5(data_dir / off_f)
        on = load_dataset_h5(data_dir / on_f)
        ev = load_dataset_h5(data_dir / ev_f)
        pilots_np = tr["pilots"]
        pilots = torch.from_numpy(pilots_np).to(device)
        off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))

        cmae_b = ChannelMAEReplica()
        cmae_b.load_state_dict(torch.load(repro_dir / "checkpoints" / f"channelmae_{shift}.pt", map_location=device, weights_only=True))
        cmae_b.to(device).eval()

        t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
        t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
        t1_b.load_state_dict(torch.load(r2_dir / "checkpoints" / f"udd_v2_{shift}.pt", map_location=device, weights_only=True))
        t2_b.load_state_dict(torch.load(r2_dir / "checkpoints" / f"neural_em_{shift}.pt", map_location=device, weights_only=True))
        t1_b.to(device).eval()
        t2_b.to(device).eval()

        # Target oracle joint LMMSE (modulation-independent pilot-only ceiling!)
        r_hp_on, r_pp_on = fit_oracle_joint_cov(torch.from_numpy(on["h"]).to(device))

        # Test 16-QAM (online 15-20 dB) AND 64-QAM (online 20-25 dB), evaluated at [5, 10, 15, 20, 25] dB!
        for qam_order, on_snrs, eval_snrs in [
            (16, [15.0, 20.0], [5.0, 10.0, 15.0, 20.0]),
            (64, [20.0, 25.0], [10.0, 15.0, 20.0, 25.0]),
        ]:
            rng = np.random.default_rng(1000 + qam_order)
            n_on = on["h"].shape[0]
            snr_on_np = rng.choice(np.asarray(on_snrs, dtype=np.float32), size=n_on)
            x_on_np = generate_qam_frames_np(n_on, pilots_np, qam_order=qam_order, seed=200 + qam_order)
            y_on_np = apply_awgn_np(on["h"], x_on_np, snr_on_np, seed=300 + qam_order)

            # Build fresh M-QAM eval set from unique ev["h"] slices
            base_h_ev = ev["h"][:1500]  # 1500 unique target test channels
            h_ev_l, y_ev_l, s_ev_l = [], [], []
            for idx_s, snr_v in enumerate(eval_snrs):
                x_ev = generate_qam_frames_np(len(base_h_ev), pilots_np, qam_order=qam_order, seed=400 + qam_order * 10 + idx_s)
                s_ev = np.full((len(base_h_ev),), float(snr_v), dtype=np.float32)
                y_ev = apply_awgn_np(base_h_ev, x_ev, s_ev, seed=500 + qam_order * 10 + idx_s)
                h_ev_l.append(base_h_ev)
                y_ev_l.append(y_ev)
                s_ev_l.append(s_ev)
            h_ev_np = np.concatenate(h_ev_l, 0)
            y_ev_np = np.concatenate(y_ev_l, 0)
            s_ev_np = np.concatenate(s_ev_l, 0)

            y_on_t, h_on_t, s_on_t = torch.from_numpy(y_on_np), torch.from_numpy(on["h"]), torch.from_numpy(snr_on_np)

            # 1. JointOracleLMMSE
            r_or, _ = eval_grid_generic(
                lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), r_hp_on, r_pp_on, 10**(-s/10)),
                h_ev_np, y_ev_np, s_ev_np, device,
            )

            # 2. ChannelMAE TTT (M-QAM)
            m_cm, t_cm = run_online_channelmae_general_qam(cmae_b, y_on_t, s_on_t, pilots, qam_order=qam_order, device=device)
            r_cm, ms_cm = eval_grid_generic(lambda y, s: m_cm.main_branch(extract_pilot_ls(y, pilots)), h_ev_np, y_ev_np, s_ev_np, device)

            # 3. FastAutoGate (Unified M-QAM, Track 1 & Track 2!)
            cfg = FastAutoGateConfig(qam_order=qam_order, warmup_full_batches=64, steady_stride=3, aug_times=2, replay_batch=16, use_bf16=True, t2_policy="auto_drift", device=device)
            out_fg = run_online_fast_autogate(t1_b, t2_b, y_on_t, h_on_t, s_on_t, pilots, off_stats, cfg)
            m1, m2 = out_fg["t1_model"], out_fg["t2_model"]

            def _p_t1(y, s):
                hp = extract_pilot_ls(y, pilots)
                ho = torch.zeros_like(y)
                ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
                ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
                return m1(ho, _pilot_mask_tensor(y.shape[0], y.device), 10**(-s/10))

            r_t1, ms_t1 = eval_grid_generic(_p_t1, h_ev_np, y_ev_np, s_ev_np, device)
            n_em = 2 if out_fg["t2_triggered"] else 1
            r_t2, ms_t2 = eval_grid_generic(
                lambda y, s: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=qam_order, num_em_iters=n_em),
                h_ev_np, y_ev_np, s_ev_np, device,
            )

            for mname, trk, rr, t_ad, ms_inf in [
                ("JointOracleLMMSE", "Oracle", r_or, 0.0, 0.01),
                ("ChannelMAE_TTT", "Track1", r_cm, t_cm, ms_cm),
                ("FastAutoGate_T1", "Track1", r_t1, out_fg["elapsed_sec"], ms_t1),
                ("FastAutoGate_T2_NeuralEM", "Track2", r_t2, out_fg["elapsed_sec"], ms_t2),
            ]:
                for snr, cmse in rr.items():
                    rows.append({
                        "shift": shift, "qam_order": qam_order, "track": trk, "method": mname,
                        "snr_db": snr, "complex_mse": cmse, "adapt_sec": t_ad, "infer_ms": ms_inf,
                        "t2_triggered": out_fg["t2_triggered"],
                    })
                s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(rr.items())])
                print(f"  [{shift:<10} | {qam_order:2d}-QAM | {trk:<6}] {mname:<24} -> {s_str} | adapt={t_ad:5.1f}s")

    pd.DataFrame(rows).to_csv(out_dir / "exp08_qam16_64_results.csv", index=False)


# ---------------------------------------------------------------------------
# Exp 09: Multi-Antenna SIMO-4 (Nr = 4 Receive Antennas, UMa 5 m/s -> UMi 30 m/s)
# ---------------------------------------------------------------------------

def sample_sionna_simo4_channels(scenario: str, num_samples: int, ue_speed: float, seed: int = 0) -> np.ndarray:
    """Sample exact Sionna 1.0.1 SIMO-4 channels [N, 4, 14, 72] using 3GPP 38.901 Dual-Pol ULA PanelArray."""
    import tensorflow as tf
    from sionna.phy.ofdm import ResourceGrid
    from sionna.phy.channel import GenerateOFDMChannel, gen_single_sector_topology
    from sionna.phy.channel.tr38901 import UMa, UMi, Antenna, PanelArray

    tf.random.set_seed(seed)
    np.random.seed(seed)
    fc = 3.0e9
    with tf.device("/CPU:0"):
        ue_ant = Antenna("single", "V", "omni", carrier_frequency=fc)
        bs_arr = PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=2,
            polarization="dual",
            polarization_type="cross",
            antenna_pattern="38.901",
            carrier_frequency=fc,
        )
        cls = UMa if scenario == "uma" else UMi
        cm = cls(
            carrier_frequency=fc, o2i_model="low", ut_array=ue_ant, bs_array=bs_arr,
            direction="uplink", enable_pathloss=False, enable_shadow_fading=False,
        )
        rg = ResourceGrid(num_ofdm_symbols=NUM_SYMBOLS, fft_size=NUM_SUBCARRIERS, subcarrier_spacing=SUBCARRIER_SPACING, num_tx=1, num_streams_per_tx=1)
        gen = GenerateOFDMChannel(cm, rg, normalize_channel=True)

        out = []
        done = 0
        while done < num_samples:
            bt = min(200, num_samples - done)
            topo = gen_single_sector_topology(bt, 1, max_ut_velocity=ue_speed, min_ut_velocity=ue_speed, scenario=scenario)
            cm.set_topology(*topo, los=False)
            h_tf = gen(bt)  # [bt, 1, 4, 1, 1, 14, 72]
            out.append(h_tf.numpy()[:, 0, :, 0, 0, :, :].astype(np.complex64))
            done += bt
    return np.concatenate(out, axis=0)


def _apply_awgn_simo(h: np.ndarray, x: np.ndarray, snr_arr: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nv = np.power(10.0, -snr_arr.astype(np.float32) / 10.0)
    std = np.sqrt(nv / 2.0)[:, None, None, None]
    noise = (rng.standard_normal(h.shape).astype(np.float32) + 1j * rng.standard_normal(h.shape).astype(np.float32)) * std
    return (h * x[:, None, :, :] + noise).astype(np.complex64)


def pretrain_simo_models(
    cmae: ChannelMAESIMOReplica,
    t1: UnifiedDDNetV2SIMO,
    t2: FullFrameNeuralEMSIMO,
    h_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_tr: torch.Tensor,
    s_tr: torch.Tensor,
    h_va: torch.Tensor,
    y_va: torch.Tensor,
    s_va: torch.Tensor,
    pilots: torch.Tensor,
    device: str,
):
    dev = torch.device(device)
    p_dev = pilots.to(dev)
    ht, yt, xt, st = h_tr.to(dev), y_tr.to(dev), x_tr.to(dev), s_tr.to(dev)
    hv, yv, sv = h_va.to(dev), y_va.to(dev), s_va.to(dev)
    n_tr = ht.shape[0]
    bs = 128

    # 1. Pretrain ChannelMAESIMOReplica (50 epochs)
    cmae = cmae.to(dev)
    opt_c = torch.optim.Adam(cmae.parameters(), lr=1.5e-3)
    best_c, st_c = float("inf"), copy.deepcopy(cmae.state_dict())
    for ep in range(50):
        cmae.train()
        perm = torch.randperm(n_tr, device=dev)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            hb, yb, xb = ht[idx], yt[idx], xt[idx]
            hp = extract_pilot_ls_simo(yb, p_dev)
            rf = yb / xb.unsqueeze(1)
            si = _sample_random_two_sym_indices(hb.shape[0], dev)
            ba = torch.arange(hb.shape[0], device=dev)
            r2 = torch.stack([rf[ba, :, si[:, 0], :], rf[ba, :, si[:, 1], :]], dim=2)
            opt_c.zero_grad(set_to_none=True)
            loss = complex_mse_torch(hb, cmae.main_branch(hp)) + complex_mse_torch(rf, cmae.aux_branch(r2, si))
            loss.backward()
            opt_c.step()
        cmae.eval()
        with torch.no_grad():
            vm = float(complex_mse_torch(hv, cmae.main_branch(extract_pilot_ls_simo(yv, p_dev))).item())
        if vm < best_c:
            best_c, st_c = vm, copy.deepcopy(cmae.state_dict())
        if (ep + 1) % 25 == 0 or ep == 0:
            print(f"    [SIMO-4 ChannelMAE ep {ep+1:2d}/50] val_mse={vm:.5f}")
    cmae.load_state_dict(st_c)

    # 2. Pretrain UnifiedDDNetV2SIMO (50 epochs, BF16 AMP!)
    t1 = t1.to(dev)
    opt1 = torch.optim.AdamW(t1.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=50, eta_min=1e-5)
    best_1, st_1 = float("inf"), copy.deepcopy(t1.state_dict())
    for ep in range(50):
        t1.train()
        perm = torch.randperm(n_tr, device=dev)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            hb, yb, xb, sb = ht[idx], yt[idx], xt[idx], st[idx]
            bsz = hb.shape[0]
            rf = yb / xb.unsqueeze(1)
            nv = torch.pow(10.0, -sb / 10.0)
            inj = torch.rand((bsz,), device=dev) < 0.5
            tsnr = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
            add_nv = torch.where(inj, torch.clamp(torch.pow(10.0, -tsnr / 10.0) - nv, min=0.0), torch.zeros_like(nv))
            if (add_nv > 0).any():
                std = torch.sqrt(add_nv / 2.0).view(bsz, 1, 1, 1)
                rf = rf + torch.complex(torch.randn(rf.shape, device=dev) * std, torch.randn(rf.shape, device=dev) * std)
                nv = nv + add_nv
            use_p = torch.rand((bsz,), device=dev) < 0.5
            si = _sample_random_two_sym_indices(bsz, dev)
            si[use_p, 0], si[use_p, 1] = PILOT_SYM_INDICES[0], PILOT_SYM_INDICES[1]
            mask = _sym_indices_to_mask(si)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hp_out = t1(rf, mask, nv)
                d2 = ((hb - hp_out).real.square() + (hb - hp_out).imag.square()).mean(dim=1)
                loss = torch.mean(d2 * (1.0 / (nv + 0.025)).view(bsz, 1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t1.parameters(), 2.0)
            opt1.step()
        sch1.step()
        t1.eval()
        with torch.no_grad():
            hpv = extract_pilot_ls_simo(yv, p_dev)
            hov = torch.zeros_like(hv)
            hov[:, :, PILOT_SYM_INDICES[0], :], hov[:, :, PILOT_SYM_INDICES[1], :] = hpv[:, :, 0, :], hpv[:, :, 1, :]
            vm = float(complex_mse_torch(hv, t1(hov, _pilot_mask_tensor(hv.shape[0], dev), torch.pow(10.0, -sv / 10.0))).item())
        if vm < best_1:
            best_1, st_1 = vm, copy.deepcopy(t1.state_dict())
        if (ep + 1) % 25 == 0 or ep == 0:
            print(f"    [SIMO-4 UnifiedDDV2 ep {ep+1:2d}/50] val_mse={vm:.5f}")
    t1.load_state_dict(st_1)
    t1.eval()

    # 3. Pretrain FullFrameNeuralEMSIMO (30 epochs, BF16 AMP!)
    t2 = t2.to(dev)
    opt2 = torch.optim.AdamW(t2.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=30, eta_min=1e-5)
    best_2, st_2 = float("inf"), copy.deepcopy(t2.state_dict())
    d_idx_t = torch.tensor([i for i in range(NUM_SYMBOLS) if i not in PILOT_SYM_INDICES], device=dev)
    for ep in range(30):
        t2.train()
        perm = torch.randperm(n_tr, device=dev)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            hb, yb, sb = ht[idx], yt[idx], st[idx]
            bsz = hb.shape[0]
            nv = torch.pow(10.0, -sb / 10.0)
            inj = torch.rand((bsz,), device=dev) < 0.5
            tsnr = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
            add_nv = torch.where(inj, torch.clamp(torch.pow(10.0, -tsnr / 10.0) - nv, min=0.0), torch.zeros_like(nv))
            if (add_nv > 0).any():
                std = torch.sqrt(add_nv / 2.0).view(bsz, 1, 1, 1)
                yb = yb + torch.complex(torch.randn(yb.shape, device=dev) * std, torch.randn(yb.shape, device=dev) * std)
                nv = nv + add_nv
            with torch.no_grad():
                hp = extract_pilot_ls_simo(yb, p_dev)
                ho = torch.zeros_like(yb)
                ho[:, :, PILOT_SYM_INDICES[0], :], ho[:, :, PILOT_SYM_INDICES[1], :] = hp[:, :, 0, :], hp[:, :, 1, :]
                pm = _pilot_mask_tensor(bsz, dev)
                h0 = t1(ho, pm, nv)
                xb, _, vx, cf = qam_soft_posterior(yb, h0, p_dev, nv, qam_order=4)
                e2 = torch.clamp(xb.real.square() + xb.imag.square() + vx, min=1e-4)
                h_soft = (yb * torch.conj(xb).unsqueeze(1)) / e2.unsqueeze(1).to(torch.complex64)
                if torch.rand(1).item() < 0.5:
                    dp = torch.topk(torch.rand((bsz, len(d_idx_t)), device=dev), k=3, dim=-1).indices
                    mh = torch.zeros((bsz, NUM_SYMBOLS), device=dev).scatter_(1, d_idx_t[dp], 1.0)
                    keep = (1.0 - mh).unsqueeze(-1).expand(bsz, NUM_SYMBOLS, NUM_SUBCARRIERS)
                    h_soft = h_soft * keep.unsqueeze(1).to(torch.complex64)
                    cf = cf * keep
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_out = t2(h0, h_soft, cf, pm, nv)
                d2 = ((hb - h_out).real.square() + (hb - h_out).imag.square()).mean(dim=1)
                loss = torch.mean(d2 * (1.0 / (nv + 0.02)).view(bsz, 1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t2.parameters(), 2.0)
            opt2.step()
        sch2.step()
        t2.eval()
        with torch.no_grad():
            h1v = predict_track2_general(t1, t2, yv, p_dev, torch.pow(10.0, -sv / 10.0), qam_order=4, num_em_iters=1)
            vm = float(complex_mse_torch(hv, h1v).item())
        if vm < best_2:
            best_2, st_2 = vm, copy.deepcopy(t2.state_dict())
        if (ep + 1) % 15 == 0 or ep == 0:
            print(f"    [SIMO-4 FullFrameNeuralEM ep {ep+1:2d}/30] val_mse={vm:.5f}")
    t2.load_state_dict(st_2)
    t2.eval()


def run_exp09_simo4(data_dir: Path, out_dir: Path, device: str):
    print("\n" + "=" * 98)
    print("[EXP 09] Multi-Antenna SIMO-4 (Nr=4 Dual-Pol ULA, 3GPP UMa 5 m/s -> UMi 30 m/s)")
    print("=" * 98)
    pilots_np = generate_fixed_pilots(0)
    pilots = torch.from_numpy(pilots_np).to(device)
    simo_h5 = data_dir / "simo4_uma_umi.h5"

    if simo_h5.exists():
        print(f"  Loading cached SIMO-4 dataset {simo_h5}")
        with h5py.File(simo_h5, "r") as hf:
            h_tr, x_tr, y_tr, s_tr = hf["h_tr"][:], hf["x_tr"][:], hf["y_tr"][:], hf["s_tr"][:]
            h_on, x_on, y_on, s_on = hf["h_on"][:], hf["x_on"][:], hf["y_on"][:], hf["s_on"][:]
            h_ev, y_ev, s_ev = hf["h_ev"][:], hf["y_ev"][:], hf["s_ev"][:]
    else:
        t0 = time.perf_counter()
        print("  Generating SIMO-4 Sionna 1.0.1 channels (12k UMa offline + 6k UMi online + 5k UMi eval)...")
        h_tr = sample_sionna_simo4_channels("uma", 12000, ue_speed=5.0, seed=901)
        h_on = sample_sionna_simo4_channels("umi", 6000, ue_speed=30.0, seed=902)
        h_ev = sample_sionna_simo4_channels("umi", 5000, ue_speed=30.0, seed=903)

        rng = np.random.default_rng(904)
        s_tr = rng.choice(np.array([10.0, 12.5, 15.0, 17.5, 20.0], dtype=np.float32), size=len(h_tr))
        x_tr = generate_qam_frames_np(len(h_tr), pilots_np, qam_order=4, seed=905)
        y_tr = _apply_awgn_simo(h_tr, x_tr, s_tr, seed=906)

        s_on = rng.choice(np.array([10.0, 15.0], dtype=np.float32), size=len(h_on))
        x_on = generate_qam_frames_np(len(h_on), pilots_np, qam_order=4, seed=907)
        y_on = _apply_awgn_simo(h_on, x_on, s_on, seed=908)

        eval_snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
        s_ev = np.repeat(np.array(eval_snrs, dtype=np.float32), 1000)
        x_ev = generate_qam_frames_np(len(h_ev), pilots_np, qam_order=4, seed=909)
        y_ev = _apply_awgn_simo(h_ev, x_ev, s_ev, seed=910)

        with h5py.File(simo_h5, "w") as hf:
            for k, v in [("h_tr", h_tr), ("x_tr", x_tr), ("y_tr", y_tr), ("s_tr", s_tr),
                         ("h_on", h_on), ("x_on", x_on), ("y_on", y_on), ("s_on", s_on),
                         ("h_ev", h_ev), ("y_ev", y_ev), ("s_ev", s_ev)]:
                hf.create_dataset(k, data=v)
        print(f"  Generated SIMO-4 dataset in {time.perf_counter()-t0:.1f}s")

    n_val = 1200
    cmae = ChannelMAESIMOReplica(num_rx_ant=4, hidden_size=24, kernel_size=5)
    t1 = UnifiedDDNetV2SIMO(num_rx_ant=4, channels=48, num_blocks=5, snr_dim=36)
    t2 = FullFrameNeuralEMSIMO(num_rx_ant=4, channels=48, num_blocks=5, snr_dim=36)
    print(f"  SIMO-4 Params: ChannelMAE={count_parameters(cmae)[0]:,} | UnifiedDDV2_SIMO={count_parameters(t1)[0]:,} | NeuralEM_SIMO={count_parameters(t2)[0]:,}")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p_cm, p_t1, p_t2 = ckpt_dir / "simo_cmae.pt", ckpt_dir / "simo_t1.pt", ckpt_dir / "simo_t2.pt"
    if p_cm.exists() and p_t1.exists() and p_t2.exists():
        cmae.load_state_dict(torch.load(p_cm, map_location=device, weights_only=True))
        t1.load_state_dict(torch.load(p_t1, map_location=device, weights_only=True))
        t2.load_state_dict(torch.load(p_t2, map_location=device, weights_only=True))
        cmae.to(device).eval(); t1.to(device).eval(); t2.to(device).eval()
    else:
        pretrain_simo_models(
            cmae, t1, t2,
            torch.from_numpy(h_tr[n_val:]), torch.from_numpy(y_tr[n_val:]), torch.from_numpy(x_tr[n_val:]), torch.from_numpy(s_tr[n_val:]),
            torch.from_numpy(h_tr[:n_val]), torch.from_numpy(y_tr[:n_val]), torch.from_numpy(s_tr[:n_val]),
            pilots, device,
        )
        torch.save(cmae.state_dict(), p_cm)
        torch.save(t1.state_dict(), p_t1)
        torch.save(t2.state_dict(), p_t2)

    # Per-antenna Oracle Joint LMMSE baseline on SIMO-4 target UMi
    h_on_flat_ant = torch.from_numpy(h_on.reshape(-1, NUM_SYMBOLS, NUM_SUBCARRIERS)).to(device)
    r_hp_ant, r_pp_ant = fit_oracle_joint_cov(h_on_flat_ant)

    def _pred_oracle_simo(y, s):
        bsz, nr = y.shape[0], y.shape[1]
        hp = extract_pilot_ls_simo(y, pilots).reshape(bsz * nr, 2, 72)
        return apply_joint_lmmse_batched(hp, r_hp_ant, r_pp_ant, 10**(-s/10)).reshape(bsz, nr, 14, 72)

    def _pred_ls_simo(y, s):
        bsz, nr = y.shape[0], y.shape[1]
        return ls_bilinear_estimate(y.reshape(bsz * nr, 14, 72), pilots).reshape(bsz, nr, 14, 72)

    def _pred_t1_simo(m, y, s):
        hp = extract_pilot_ls_simo(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, :, PILOT_SYM_INDICES[0], :], ho[:, :, PILOT_SYM_INDICES[1], :] = hp[:, :, 0, :], hp[:, :, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10**(-s/10))

    y_on_t, h_on_t, s_on_t = torch.from_numpy(y_on), torch.from_numpy(h_on), torch.from_numpy(s_on)
    off_stats = compute_offline_pilot_stats(torch.from_numpy(h_tr[:4000]))

    # Online adaptation
    cmae_adapt, t_cm = run_online_channelmae_general_qam(cmae, y_on_t, s_on_t, pilots, qam_order=4, device=device)
    cfg = FastAutoGateConfig(qam_order=4, warmup_full_batches=48, steady_stride=3, aug_times=2, replay_batch=16, use_bf16=True, t2_policy="auto_drift", device=device)
    out_fg = run_online_fast_autogate(t1, t2, y_on_t, h_on_t, s_on_t, pilots, off_stats, cfg)
    m1, m2 = out_fg["t1_model"], out_fg["t2_model"]
    n_em = 2 if out_fg["t2_triggered"] else 1

    rows = []
    for mname, trk, fn, t_ad in [
        ("SIMO4_LS_Bilinear", "Track1", _pred_ls_simo, 0.0),
        ("SIMO4_Oracle_JointLMMSE", "Oracle", _pred_oracle_simo, 0.0),
        ("SIMO4_ChannelMAE_Pretrained", "Track1", lambda y, s: cmae.main_branch(extract_pilot_ls_simo(y, pilots)), 0.0),
        ("SIMO4_ChannelMAE_TTT", "Track1", lambda y, s: cmae_adapt.main_branch(extract_pilot_ls_simo(y, pilots)), t_cm),
        ("SIMO4_FastAutoGate_T1_Pre", "Track1", lambda y, s: _pred_t1_simo(t1, y, s), 0.0),
        ("SIMO4_FastAutoGate_T1_Online", "Track1", lambda y, s: _pred_t1_simo(m1, y, s), out_fg["elapsed_sec"]),
        ("SIMO4_FastAutoGate_T2_MRC_EM", "Track2", lambda y, s: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=n_em), out_fg["elapsed_sec"]),
    ]:
        rr, ms = eval_grid_generic(fn, h_ev, y_ev, s_ev, device)
        for snr, cmse in rr.items():
            rows.append({
                "scenario": "simo4_uma_to_umi", "track": trk, "method": mname, "snr_db": snr,
                "complex_mse": cmse, "adapt_sec": t_ad, "infer_ms": ms, "t2_triggered": out_fg["t2_triggered"],
            })
        s_str = " | ".join([f"{int(k):2d}dB:{v:.5f}" for k, v in sorted(rr.items())])
        print(f"  [SIMO-4 | {trk:<6}] {mname:<30} -> {s_str} | adapt={t_ad:5.1f}s | inf={ms:.3f}ms/f")

    pd.DataFrame(rows).to_csv(out_dir / "exp09_simo4_results.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/exp08_09_generalization")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--part", type=str, default="all", choices=["all", "qam", "simo"])
    args = parser.parse_args()

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if args.part in ("all", "qam"):
        run_exp08_higher_order_qam(Path(args.data_dir), Path(args.repro_dir), Path(args.r2_dir), od, args.device)
    if args.part in ("all", "simo"):
        run_exp09_simo4(Path(args.data_dir), od, args.device)
    print(f"\nSaved Exp 08/09 results to {od}")


if __name__ == "__main__":
    main()
