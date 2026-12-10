"""Paper Supplementary Experiment E7 (Overall Performance, Seed Paper Fig. 14 + LDPC BER/BLER + Indep Test).

Implements ALL Seed Paper Figure 14 baselines fairly in strict complex MSE:
  - LS_Bilinear (Track 1)
  - ALMMSE_TargetOracle & JointLMMSE_TargetOracle (Oracle)
  - HA03_Channelformer (Frozen & Pseudo-label Online, faithful PyTorch port of cebed/models/transformers.py)
  - DnCNN (Frozen & Pseudo-label Online, faithful PyTorch port of cebed/models/DnCNN.py)
  - ChannelMAE (Frozen & Official TTT Online)
  - PseudoLabel_Online (UnifiedDDNetV2 updated naively with hard Y/x_hard pseudo-labels, no SoftEM/N2N/gating)
  - Supervised_Online_Oracle (UnifiedDDNetV2 updated online using ground-truth target H!)
  - SoftEM_Classical (Track 2 classical full-frame baseline)
  - Ours_T1 (Frozen & Online FastAutoGate v2, strict pilot-only)
  - Ours_T2 (Frozen & Online FastAutoGate v2, FIXED num_em_iters=2)

Evaluated on:
  1. Standard eval sets (`rt2_eval.h5`, `umi_eval.h5`, `tdlc_eval.h5`)
  2. Fresh independent LDPC-coded test sets (`rt2_eval_indep.h5`, `umi_eval_indep.h5`, unseen seeds!)
  3. 3 independent repeats (`seeds = [42, 100, 2026]`) for all online methods (Mean ± Std)
  4. End-to-End Uncoded QPSK BER + Coded 5G LDPC (658/1024) BER & BLER on the independent test sets!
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
import torch.nn as nn
import torch.nn.functional as F

from channel_adapt.baselines import (
    apply_joint_lmmse_batched,
    apply_sequential_almmse,
    extract_pilot_ls,
    fit_oracle_joint_cov,
    fit_oracle_separable_cov,
    ls_bilinear_estimate,
)
from channel_adapt.data_gen import (
    CODERATE,
    DATA_SYM_INDICES,
    NUM_BITS_PER_SYMBOL,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYM_INDICES,
    apply_awgn_np,
    generate_ldpc_qpsk_frames,
    load_dataset_h5,
    sample_rt_channels,
    sample_sionna_3gpp_channels,
)
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch, complex_to_ri, ri_to_complex
from channel_adapt.neural_models import ChannelMAEReplica
from channel_adapt.online_trainers import _pilot_mask_tensor, run_online_channelmae
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2
from channel_adapt.semiblind_em import solve_2d_wiener_pcg
from channel_adapt.symbol_recovery import qpsk_hard_recovery, qpsk_soft_posterior

FIXED_EM_ITERS = 2


@torch.no_grad()
def classical_soft_em_est(y: torch.Tensor, pilots: torch.Tensor, rf: torch.Tensor, rt: torch.Tensor, noise_var: float, num_iters: int = 3) -> torch.Tensor:
    """Classical Track 2 full-frame semi-blind Soft-EM 2D Wiener estimator (Oracle R_f, R_t)."""
    h_cur = apply_sequential_almmse(extract_pilot_ls(y, pilots), rf, rt, noise_var)
    for _ in range(num_iters):
        x_bar, v_x, _ = qpsk_soft_posterior(y, h_cur, pilots, noise_var)
        eff_v = float(noise_var) + (h_cur.real.square() + h_cur.imag.square()) * v_x
        eff_v = torch.clamp(eff_v, min=1e-5)
        lam = (x_bar.real.square() + x_bar.imag.square()) / eff_v
        b_rhs = (y * torch.conj(x_bar)) / eff_v.to(torch.complex64)
        h_cur = solve_2d_wiener_pcg(b_rhs, lam, rt, rf, num_cg_iters=12)
    return h_cur


# ---------------------------------------------------------------------------
# Faithful PyTorch Ports of Seed Paper Baselines (HA03/Channelformer & DnCNN)
# ---------------------------------------------------------------------------
class HA03ChannelformerReplica(nn.Module):
    """Faithful port of CeBed HA02/HA03 Channelformer (`cebed/models/transformers.py`).

    Input: pilot LS H_p [B, 2, 72] complex -> real-stacked [B, 2, 144] channel tokens
    -> 1-layer Transformer encoder (2 heads, key_dim=72, ff_dim=144)
    -> Conv2D decoder (num_dc_layers=3, hidden=12) + upsampling to [B, 14, 72] complex!
    """

    def __init__(self, hidden_size: int = 16, num_dc_layers: int = 3):
        super().__init__()
        self.d_model = 2 * NUM_SUBCARRIERS  # 144
        self.attn = nn.MultiheadAttention(embed_dim=self.d_model, num_heads=2, dropout=0.1, batch_first=True)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.Dropout(0.1),
        )
        self.ln2 = nn.LayerNorm(self.d_model)
        dec = [nn.Conv2d(2, hidden_size, kernel_size=3, padding=1), nn.ReLU()]
        for _ in range(num_dc_layers):
            dec += [nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1), nn.ReLU()]
        self.decoder = nn.Sequential(*dec)
        # Learnable temporal upsampling 2 -> 14 symbols + spatial refinement
        self.time_up = nn.Linear(2, NUM_SYMBOLS)
        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_size, 2, kernel_size=3, padding=1),
        )

    def forward(self, hp: torch.Tensor) -> torch.Tensor:
        # hp: [B, 2, 72] complex
        bsz = hp.shape[0]
        x = torch.stack([hp.real, hp.imag], dim=1).float()  # [B, 2, 2, 72]
        tok = x.reshape(bsz, 2, self.d_model)
        a, _ = self.attn(tok, tok, tok, need_weights=False)
        tok = self.ln1(tok + a)
        tok = self.ln2(tok + self.ffn(tok))
        lat = tok.reshape(bsz, 2, 2, NUM_SUBCARRIERS)
        feat = self.decoder(lat)  # [B, C, 2, 72]
        # Upsample time dim 2 -> 14
        feat_up = self.time_up(feat.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)  # [B, C, 14, 72]
        out = self.out_conv(feat_up)
        return ri_to_complex(out)


class DnCNNReplica(nn.Module):
    """Faithful port of CeBed 2-stage DnCNN (`cebed/models/DnCNN.py`, depth=5, filters=64).

    Takes bilinear-interpolated LS [B, 14, 72] complex and predicts residual noise in 2 stages:
        out = h_ls - noise1(h_ls) - noise2(h_ls - noise1(h_ls)).
    """

    def __init__(self, depth: int = 5, filters: int = 64):
        super().__init__()

        def make_stage():
            layers = [nn.Conv2d(2, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU(inplace=True)]
            for _ in range(depth - 2):
                layers += [nn.Conv2d(filters, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU(inplace=True)]
            layers.append(nn.Conv2d(filters, 2, 3, padding=1, bias=False))
            return nn.Sequential(*layers)

        self.stage1 = make_stage()
        self.stage2 = make_stage()

    def forward(self, h_ls: torch.Tensor) -> torch.Tensor:
        x = complex_to_ri(h_ls)
        x1 = x - self.stage1(x)
        x2 = x1 - self.stage2(x1)
        return ri_to_complex(x2)


def pretrain_baseline_model(
    model: nn.Module,
    kind: str,
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    pilots: torch.Tensor,
    epochs: int = 50,
    batch_size: int = 128,
    device: str = "cuda",
) -> nn.Module:
    dev = torch.device(device)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    y_tr, h_tr = torch.from_numpy(tr_data["y"]).to(dev), torch.from_numpy(tr_data["h"]).to(dev)
    y_va, h_va = torch.from_numpy(va_data["y"]).to(dev), torch.from_numpy(va_data["h"]).to(dev)

    best_v, best_st = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(y_tr.shape[0], device=dev)
        for st in range(0, y_tr.shape[0], batch_size):
            idx = perm[st : st + batch_size]
            yb, hb = y_tr[idx], h_tr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(extract_pilot_ls(yb, pilots)) if kind == "ha03" else model(ls_bilinear_estimate(yb, pilots))
                loss = complex_mse_torch(hb, pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            mses = []
            for st in range(0, y_va.shape[0], 256):
                yb, hb = y_va[st : st + 256], h_va[st : st + 256]
                pred = model(extract_pilot_ls(yb, pilots)) if kind == "ha03" else model(ls_bilinear_estimate(yb, pilots))
                mses.append(float(complex_mse_torch(hb, pred).item()))
            vm = float(np.mean(mses))
        if vm < best_v:
            best_v, best_st = vm, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_st)
    model.eval()
    print(f"    Pretrained {kind} ({sum(p.numel() for p in model.parameters()):,} params, best val MSE={best_v:.5f})")
    return model


def run_online_pseudolabel_baseline(
    model_base: nn.Module,
    kind: str,
    y_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    lr: float = 5e-4,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[nn.Module, float]:
    """Standard Pseudo-label Online adaptation (matches online_adapt_ha03.py / online_adapt_dncnn.py)."""
    dev = torch.device(device)
    model = copy.deepcopy(model_base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    p_dev = pilots.to(dev)
    t0 = time.perf_counter()

    for start in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        nv = torch.pow(10.0, -snrb / 10.0)
        hp = extract_pilot_ls(yb, p_dev)

        model.eval()
        with torch.no_grad():
            if kind == "ha03":
                h_hat = model(hp)
            elif kind == "dncnn":
                h_hat = model(ls_bilinear_estimate(yb, p_dev))
            else:
                ho = torch.zeros_like(yb)
                ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
                h_hat = model(ho, _pilot_mask_tensor(yb.shape[0], dev), nv)
            x_hard, _ = qpsk_hard_recovery(yb, h_hat, p_dev, nv)
            r_pl = yb / x_hard
            r_pl[:, 3, :], r_pl[:, 10, :] = hp[:, 0, :], hp[:, 1, :]

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if kind == "ha03":
                pred = model(hp)
            elif kind == "dncnn":
                pred = model(ls_bilinear_estimate(yb, p_dev))
            else:
                ho = torch.zeros_like(yb)
                ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
                pred = model(ho, _pilot_mask_tensor(yb.shape[0], dev), nv)
            loss = complex_mse_torch(r_pl, pred)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    return model, time.perf_counter() - t0


def run_supervised_online_oracle(
    t1_base: UnifiedDDNetV2,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[UnifiedDDNetV2, float]:
    """Supervised Online Oracle: updates UnifiedDDNetV2 using TRUE target-domain H (upper bound!)."""
    dev = torch.device(device)
    model = copy.deepcopy(t1_base).to(dev)
    ema = copy.deepcopy(model).to(dev).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=5.5e-4, weight_decay=1e-4)
    p_dev = pilots.to(dev)
    t0 = time.perf_counter()
    for start in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        nv = torch.pow(10.0, -snrb / 10.0)
        bsz = yb.shape[0]
        hp = extract_pilot_ls(yb, p_dev)
        ho = torch.zeros_like(yb)
        ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
        # Clean + 0-12 dB SNR-injected views (same calibration as FastAutoGate, but with TRUE H target!)
        syn_snr = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
        add_nv = torch.clamp(torch.pow(10.0, -syn_snr / 10.0) - nv, min=0.0)
        std = torch.sqrt(add_nv / 2.0).view(bsz, 1, 1)
        ho_n = ho + torch.complex(torch.randn(ho.shape, device=dev) * std, torch.randn(ho.shape, device=dev) * std)
        h_in = torch.cat([ho, ho_n], 0)
        h_tgt = torch.cat([hb, hb], 0)
        nv_in = torch.cat([nv, nv + add_nv], 0)
        pm = _pilot_mask_tensor(2 * bsz, dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(h_in, pm, nv_in)
            d = (h_tgt - pred).real.square() + (h_tgt - pred).imag.square()
            w = (1.0 / (nv_in + 0.04)).view(2 * bsz, 1, 1)
            loss = torch.sum(d * w) / (w.sum() * NUM_SYMBOLS * NUM_SUBCARRIERS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            for pe, pw in zip(ema.parameters(), model.parameters()):
                pe.data.mul_(0.94).add_(pw.data, alpha=0.06)
    ema.eval()
    return ema, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Fresh Independent LDPC-Coded Test Sets + Exact Uncoded & Coded BER/BLER
# ---------------------------------------------------------------------------
def ensure_independent_test_sets(data_dir: Path, rt_root: Path):
    """Create brand-new unseen independent test sets with stored LDPC info_bits for exact BER/BLER."""
    for fname, gen_kind in [("rt2_eval_indep.h5", "rt2"), ("umi_eval_indep.h5", "umi")]:
        fpath = data_dir / fname
        if fpath.exists():
            continue
        print(f"  Generating fresh independent LDPC-coded test set {fpath} (5,000 TTIs, brand-new seeds)...")
        ref = load_dataset_h5(data_dir / ("rt2_eval.h5" if gen_kind == "rt2" else "umi_eval.h5"))
        pilots = ref["pilots"]
        snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
        n_each = 1000
        if gen_kind == "rt2":
            h_all = sample_rt_channels(rt_root, "rt2", n_each * len(snrs), split="test", seed=9991)
        else:
            h_all = sample_sionna_3gpp_channels("umi", n_each * len(snrs), ue_speed=30.0, seed=9992)

        hl, xl, yl, sl, bl = [], [], [], [], []
        for idx, snr in enumerate(snrs):
            hs = h_all[idx * n_each : (idx + 1) * n_each]
            sa = np.full((n_each,), float(snr), dtype=np.float32)
            xs, info_b = generate_ldpc_qpsk_frames(n_each, pilots, seed=9500 + (0 if gen_kind == "rt2" else 500) + idx * 17, use_ldpc=True)
            ys = apply_awgn_np(hs, xs, sa, seed=9600 + (0 if gen_kind == "rt2" else 500) + idx * 17)
            hl.append(hs); xl.append(xs); yl.append(ys); sl.append(sa); bl.append(info_b.astype(np.uint8))

        with h5py.File(fpath, "w") as hf:
            hf.create_dataset("h", data=np.concatenate(hl, 0))
            hf.create_dataset("x", data=np.concatenate(xl, 0))
            hf.create_dataset("y", data=np.concatenate(yl, 0))
            hf.create_dataset("snr_db", data=np.concatenate(sl, 0))
            hf.create_dataset("info_bits", data=np.concatenate(bl, 0))
            hf.create_dataset("pilots", data=pilots)


def load_indep_h5(fpath: Path) -> Dict[str, np.ndarray]:
    with h5py.File(fpath, "r") as hf:
        return {k: hf[k][:] for k in hf.keys()}


@torch.no_grad()
def eval_mse_and_ber_bler(
    predict_fn,
    data: Dict[str, np.ndarray],
    device: str = "cuda",
    compute_ber: bool = False,
    ldpc_bundle=None,
    batch_size: int = 256,
) -> Tuple[Dict[float, float], Dict[float, Dict[str, float]]]:
    """Evaluate exact complex MSE, plus optional uncoded BER & 5G LDPC coded BER/BLER."""
    import tensorflow as tf

    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    x_all = torch.from_numpy(data["x"])
    snr_all = data["snr_db"]
    bits_all = data.get("info_bits", None)

    mse_res: Dict[float, float] = {}
    ber_res: Dict[float, Dict[str, float]] = {}

    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        nv_val = float(10.0 ** (-snr / 10.0))
        mses = []
        unc_bit_err, unc_bit_tot = 0, 0
        cod_bit_err, cod_bit_tot = 0, 0
        blk_err, blk_tot = 0, 0

        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb, hb = y_all[bidx].to(dev), h_all[bidx].to(dev)
            h_hat = predict_fn(yb, float(snr)).to(torch.complex64)
            mses.append(float(complex_mse_torch(hb, h_hat).item()))

            if compute_ber and bits_all is not None and ldpc_bundle is not None:
                xb = x_all[bidx].to(dev)
                bsz = yb.shape[0]
                # Uncoded QPSK BER (Gray-coded real/imag sign bits on data REs)
                z = torch.conj(h_hat[:, DATA_SYM_INDICES, :]) * yb[:, DATA_SYM_INDICES, :]
                xt = xb[:, DATA_SYM_INDICES, :]
                e_re = ((z.real >= 0) != (xt.real >= 0)).sum().item()
                e_im = ((z.imag >= 0) != (xt.imag >= 0)).sum().item()
                unc_bit_err += int(e_re + e_im)
                unc_bit_tot += int(bsz * len(DATA_SYM_INDICES) * NUM_SUBCARRIERS * 2)

                # Coded 5G LDPC (658/1024) BER & BLER via Sionna APP demapper + LDPC5GDecoder
                y_d = yb[:, DATA_SYM_INDICES, :].cpu().numpy().reshape(bsz, -1)
                h_d = h_hat[:, DATA_SYM_INDICES, :].cpu().numpy().reshape(bsz, -1)
                h_pwr = np.maximum(h_d.real ** 2 + h_d.imag ** 2, 1e-6)
                y_eq = (np.conj(h_d) * y_d / h_pwr).astype(np.complex64)
                no_eq = (nv_val / h_pwr).astype(np.float32)
                demapper, decoder = ldpc_bundle
                with tf.device("/CPU:0"):
                    llr = demapper(tf.constant(y_eq), tf.constant(no_eq))
                    b_hat = decoder(llr).numpy().astype(np.uint8)
                b_true = bits_all[bidx]
                bit_diff = (b_hat != b_true)
                cod_bit_err += int(bit_diff.sum())
                cod_bit_tot += int(bit_diff.size)
                blk_err += int(np.any(bit_diff, axis=1).sum())
                blk_tot += int(bsz)

        mse_res[float(snr)] = float(np.mean(mses))
        if compute_ber and cod_bit_tot > 0:
            ber_res[float(snr)] = {
                "uncoded_ber": unc_bit_err / max(1, unc_bit_tot),
                "coded_ber": cod_bit_err / max(1, cod_bit_tot),
                "coded_bler": blk_err / max(1, blk_tot),
            }
    return mse_res, ber_res


def _pred_t1(m, y, s, pilots):
    hp = extract_pilot_ls(y, pilots)
    ho = torch.zeros_like(y)
    ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
    return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--rt-root", type=str, default="third_party/ChannelMAE/ray_tracing_data")
    parser.add_argument("--repro-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/paper_e7_overall")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, repd, r2d, od = Path(args.data_dir), Path(args.repro_dir), Path(args.r2_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ckpt_dir = od / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    ensure_independent_test_sets(dd, Path(args.rt_root))

    # Build Sionna 5G LDPC decoder bundle on CPU for exact BER/BLER
    import tensorflow as tf
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import Demapper

    n_bits = len(DATA_SYM_INDICES) * NUM_SUBCARRIERS * NUM_BITS_PER_SYMBOL
    k_bits = int(CODERATE * n_bits)
    with tf.device("/CPU:0"):
        _enc = LDPC5GEncoder(k_bits, n_bits)
        _dec = LDPC5GDecoder(_enc, hard_out=True, num_iter=20)
        _dem = Demapper("app", "qam", NUM_BITS_PER_SYMBOL)
    ldpc_bundle = (_dem, _dec)

    print("=" * 98)
    print(f"[E7 OVERALL PERFORMANCE] Full Seed-Paper Baselines + 3-Seed Indep Test + 5G LDPC BER/BLER")
    print("=" * 98)

    mse_rows, ber_rows = [], []
    seeds = [42, 100, 2026]

    scenarios = [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_offline_eval.h5", "rt2_online.h5", "rt2_eval.h5", "rt2_eval_indep.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "uma_offline_eval.h5", "umi_online.h5", "umi_eval.h5", "umi_eval_indep.h5"),
        ("uma_to_tdlc", "uma_offline_train.h5", "uma_offline_eval.h5", "tdlc_online.h5", "tdlc_eval.h5", None),
    ]

    cache_base = {}
    for sh_tag, tr_f, va_f, on_f, ev_f, indep_f in scenarios:
        base_key = "rt4_to_rt2" if sh_tag == "rt4_to_rt2" else "uma_to_umi"
        if base_key not in cache_base:
            tr = load_dataset_h5(dd / tr_f)
            va = load_dataset_h5(dd / va_f)
            pilots = torch.from_numpy(tr["pilots"]).to(dev)
            off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))

            cmae_b = ChannelMAEReplica()
            cmae_b.load_state_dict(torch.load(repd / "checkpoints" / f"channelmae_{base_key}.pt", map_location=dev, weights_only=True))
            cmae_b.to(dev).eval()

            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
            t1_b.load_state_dict(torch.load(r2d / "checkpoints" / f"udd_v2_{base_key}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(r2d / "checkpoints" / f"neural_em_{base_key}.pt", map_location=dev, weights_only=True))
            t1_b.to(dev).eval(); t2_b.to(dev).eval()

            ha03_b = HA03ChannelformerReplica()
            p_ha03 = ckpt_dir / f"ha03_{base_key}.pt"
            if p_ha03.exists():
                ha03_b.load_state_dict(torch.load(p_ha03, map_location=dev, weights_only=True))
                ha03_b.to(dev).eval()
            else:
                ha03_b = pretrain_baseline_model(ha03_b, "ha03", tr, va, pilots, epochs=50, device=args.device)
                torch.save(ha03_b.state_dict(), p_ha03)

            dncnn_b = DnCNNReplica()
            p_dnc = ckpt_dir / f"dncnn_{base_key}.pt"
            if p_dnc.exists():
                dncnn_b.load_state_dict(torch.load(p_dnc, map_location=dev, weights_only=True))
                dncnn_b.to(dev).eval()
            else:
                dncnn_b = pretrain_baseline_model(dncnn_b, "dncnn", tr, va, pilots, epochs=40, device=args.device)
                torch.save(dncnn_b.state_dict(), p_dnc)

            cache_base[base_key] = (pilots, off_stats, cmae_b, t1_b, t2_b, ha03_b, dncnn_b)

        pilots, off_stats, cmae_b, t1_b, t2_b, ha03_b, dncnn_b = cache_base[base_key]
        st = load_dataset_h5(dd / on_f)
        ev_std = load_dataset_h5(dd / ev_f)
        ev_ind = load_indep_h5(dd / indep_f) if indep_f is not None else None
        h_on_t, y_on_t, x_on_t, s_on_t = torch.from_numpy(st["h"]), torch.from_numpy(st["y"]), torch.from_numpy(st["x"]), torch.from_numpy(st["snr_db"])

        # Target-domain Oracle covariances
        rf_t, rt_t = fit_oracle_separable_cov(h_on_t.to(dev))
        rhp_t, rpp_t = fit_oracle_joint_cov(h_on_t.to(dev))

        print(f"\n>>> [E7] Scenario: {sh_tag} (std eval + {'indep LDPC eval' if ev_ind else 'OOD eval'})")

        # 1. Deterministic / Frozen / Classical / Oracle methods
        static_methods = [
            ("LS_Bilinear", "Track1", lambda y, s: ls_bilinear_estimate(y, pilots), True),
            ("ALMMSE_TargetOracle", "Oracle", lambda y, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), rf_t, rt_t, 10**(-s/10)), True),
            ("JointLMMSE_TargetOracle", "Oracle", lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), rhp_t, rpp_t, 10**(-s/10)), False),
            ("HA03_Frozen", "Track1", lambda y, s: ha03_b(extract_pilot_ls(y, pilots)), False),
            ("DnCNN_Frozen", "Track1", lambda y, s: dncnn_b(ls_bilinear_estimate(y, pilots)), False),
            ("ChannelMAE_Frozen", "Track1", lambda y, s: cmae_b.main_branch(extract_pilot_ls(y, pilots)), False),
            ("SoftEM_Classical", "Track2", lambda y, s: classical_soft_em_est(y, pilots, rf_t, rt_t, 10**(-s/10), num_iters=3), False),
            ("Ours_T1_Frozen", "Track1", lambda y, s: _pred_t1(t1_b, y, s, pilots), False),
            ("Ours_T2_Frozen", "Track2", lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), False),
        ]
        for mname, trk, fn, do_ber in static_methods:
            r_std, _ = eval_mse_and_ber_bler(fn, ev_std, args.device)
            for snr, v in r_std.items():
                mse_rows.append({"shift": sh_tag, "eval_split": "std", "seed": 0, "track": trk, "method": mname, "snr_db": snr, "complex_mse": v})
            if ev_ind is not None:
                r_ind, b_ind = eval_mse_and_ber_bler(fn, ev_ind, args.device, compute_ber=do_ber, ldpc_bundle=ldpc_bundle)
                for snr, v in r_ind.items():
                    mse_rows.append({"shift": sh_tag, "eval_split": "indep", "seed": 0, "track": trk, "method": mname, "snr_db": snr, "complex_mse": v})
                for snr, bd in b_ind.items():
                    ber_rows.append({"shift": sh_tag, "method": mname, "snr_db": snr, **bd})
            print(f"  [{trk:<6}] {mname:<25} (std) -> 5dB:{r_std[5]:.5f} | 10dB:{r_std[10]:.5f} | 15dB:{r_std[15]:.5f} | 20dB:{r_std[20]:.5f}")

        # Perfect CSI BER/BLER lower bound on indep test set
        if ev_ind is not None:
            # Evaluate Perfect CSI directly using ground-truth h_all
            dev_t = torch.device(args.device)
            h_ev_t = torch.from_numpy(ev_ind["h"])
            y_ev_t = torch.from_numpy(ev_ind["y"])
            x_ev_t = torch.from_numpy(ev_ind["x"])
            b_ev_np = ev_ind["info_bits"]
            snr_ev_np = ev_ind["snr_db"]
            for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                idx = np.where(snr_ev_np == snr)[0]
                nv_val = float(10.0 ** (-snr / 10.0))
                ub_e, ub_t, cb_e, cb_t, bl_e, bl_t = 0, 0, 0, 0, 0, 0
                for s in range(0, len(idx), 256):
                    bi = idx[s : s + 256]
                    yb, hb, xb = y_ev_t[bi].to(dev_t), h_ev_t[bi].to(dev_t), x_ev_t[bi].to(dev_t)
                    bsz = yb.shape[0]
                    z = torch.conj(hb[:, DATA_SYM_INDICES, :]) * yb[:, DATA_SYM_INDICES, :]
                    xt = xb[:, DATA_SYM_INDICES, :]
                    ub_e += int(((z.real >= 0) != (xt.real >= 0)).sum().item() + ((z.imag >= 0) != (xt.imag >= 0)).sum().item())
                    ub_t += int(bsz * len(DATA_SYM_INDICES) * NUM_SUBCARRIERS * 2)
                    y_d = yb[:, DATA_SYM_INDICES, :].cpu().numpy().reshape(bsz, -1)
                    h_d = hb[:, DATA_SYM_INDICES, :].cpu().numpy().reshape(bsz, -1)
                    hpw = np.maximum(h_d.real ** 2 + h_d.imag ** 2, 1e-6)
                    with tf.device("/CPU:0"):
                        llr = _dem(tf.constant((np.conj(h_d) * y_d / hpw).astype(np.complex64)), tf.constant((nv_val / hpw).astype(np.float32)))
                        bh = _dec(llr).numpy().astype(np.uint8)
                    bd = (bh != b_ev_np[bi])
                    cb_e += int(bd.sum()); cb_t += int(bd.size); bl_e += int(np.any(bd, axis=1).sum()); bl_t += int(bsz)
                ber_rows.append({"shift": sh_tag, "method": "Perfect_CSI", "snr_db": snr, "uncoded_ber": ub_e / ub_t, "coded_ber": cb_e / cb_t, "coded_bler": bl_e / bl_t})

        # 2. Online Adaptive Methods (3 independent seeds [42, 100, 2026]!)
        online_agg = {m: [] for m in [
            "HA03_Online", "DnCNN_Online", "ChannelMAE_TTT", "PseudoLabel_Online",
            "Supervised_Online_Oracle", "Ours_T1_Online", "Ours_T2_Online",
        ]}
        for sd_i, sd in enumerate(seeds):
            torch.manual_seed(sd); np.random.seed(sd)
            perm = torch.randperm(y_on_t.shape[0])
            yp, hp_s, xp, sp = y_on_t[perm], h_on_t[perm], x_on_t[perm], s_on_t[perm]
            do_ber_now = (sd_i == 0 and ev_ind is not None)

            m_ha, _ = run_online_pseudolabel_baseline(ha03_b, "ha03", yp, sp, pilots, lr=5e-4, device=args.device)
            m_dn, _ = run_online_pseudolabel_baseline(dncnn_b, "dncnn", yp, sp, pilots, lr=3e-4, device=args.device)
            o_cm = run_online_channelmae(cmae_b, yp, hp_s, xp, sp, pilots, device=args.device)
            m_pl, _ = run_online_pseudolabel_baseline(t1_b, "t1", yp, sp, pilots, lr=5e-4, device=args.device)
            m_sup, _ = run_supervised_online_oracle(t1_b, yp, hp_s, sp, pilots, device=args.device)
            cfg_fg = FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, device=args.device)
            o_fg = run_online_fast_autogate(t1_b, t2_b, yp, hp_s, sp, pilots, off_stats, cfg_fg)

            eval_pack = [
                ("HA03_Online", "Track1", lambda y, s: m_ha(extract_pilot_ls(y, pilots)), do_ber_now),
                ("DnCNN_Online", "Track1", lambda y, s: m_dn(ls_bilinear_estimate(y, pilots)), do_ber_now),
                ("ChannelMAE_TTT", "Track1", lambda y, s: o_cm["model"].main_branch(extract_pilot_ls(y, pilots)), do_ber_now),
                ("PseudoLabel_Online", "Track1", lambda y, s: _pred_t1(m_pl, y, s, pilots), False),
                ("Supervised_Online_Oracle", "Oracle", lambda y, s: _pred_t1(m_sup, y, s, pilots), False),
                ("Ours_T1_Online", "Track1", lambda y, s: _pred_t1(o_fg["t1_model"], y, s, pilots), do_ber_now),
                ("Ours_T2_Online", "Track2", lambda y, s: predict_track2_general(o_fg["t1_model"], o_fg["t2_model"], y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), do_ber_now),
            ]
            for mname, trk, fn, ber_flag in eval_pack:
                r_std, _ = eval_mse_and_ber_bler(fn, ev_std, args.device)
                for snr, v in r_std.items():
                    mse_rows.append({"shift": sh_tag, "eval_split": "std", "seed": sd, "track": trk, "method": mname, "snr_db": snr, "complex_mse": v})
                if ev_ind is not None:
                    r_ind, b_ind = eval_mse_and_ber_bler(fn, ev_ind, args.device, compute_ber=ber_flag, ldpc_bundle=ldpc_bundle)
                    online_agg[mname].append(r_ind)
                    for snr, v in r_ind.items():
                        mse_rows.append({"shift": sh_tag, "eval_split": "indep", "seed": sd, "track": trk, "method": mname, "snr_db": snr, "complex_mse": v})
                    for snr, bd in b_ind.items():
                        ber_rows.append({"shift": sh_tag, "method": mname, "snr_db": snr, **bd})
                else:
                    online_agg[mname].append(r_std)

        tag_ev = "indep 3-seed" if ev_ind is not None else "OOD 3-seed"
        for mname, rlist in online_agg.items():
            parts = [f"{int(k):2d}dB:{np.mean([d[k] for d in rlist]):.5f}±{np.std([d[k] for d in rlist]):.5f}" for k in [5.0, 10.0, 15.0, 20.0]]
            print(f"  [Online] {mname:<25} ({tag_ev}) -> " + " | ".join(parts))

    df_mse = pd.DataFrame(mse_rows)
    df_ber = pd.DataFrame(ber_rows)
    df_mse.to_csv(od / "e7_overall_mse.csv", index=False)
    df_ber.to_csv(od / "e7_ber_bler.csv", index=False)

    print("\n--- [E7] 5G LDPC Coded BER / BLER Summary (Independent Test Sets) ---")
    for sh in ["rt4_to_rt2", "umi_indep" if False else "uma_to_umi"]:
        sub = df_ber[df_ber["shift"] == sh]
        print(f"  Scenario: {sh}")
        for m in sub["method"].unique():
            sm = sub[sub["method"] == m].sort_values("snr_db")
            p_str = " | ".join([f"{int(r.snr_db)}dB:BER={r.coded_ber:.4f}/BLER={r.coded_bler:.3f}" for r in sm.itertuples()])
            print(f"    {m:<22} -> {p_str}")
    print(f"\nSaved E7 results to {od}")


if __name__ == "__main__":
    main()
