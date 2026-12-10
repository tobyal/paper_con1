"""Stage D/E/F/G/H: Offline Pretraining & Strictly Causal Online Adaptation Trainers.

All online adaptation methods obey strict causality and zero-leakage rules:
  - For each incoming batch t of 32 TTIs:
      1. Predict H_hat_pre using ONLY current model parameters BEFORE seeing batch t's update.
      2. Record causal online MSE(H_true, H_hat_pre) (strictly for logging/metrics, NEVER used by model!).
      3. Perform label-free online adaptation using ONLY (Y_t, pilots, known-or-blind sigma2).
  - Never accesses H_true, X_true_data, or future batches > t during adaptation.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import extract_pilot_ls
from .data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES
from .metrics import complex_mse_torch, qpsk_ser_torch, summarize_online_curve
from .neural_models import ChannelMAEReplica, HybridDelayDopplerRefiner, UnifiedDelayDopplerNet
from .online_lmmse import OnlineSelfSupervisedLMMSE
from .semiblind_em import OnlineSoftEMEstimator
from .symbol_recovery import (
    estimate_noise_var_from_pilots,
    qpsk_hard_recovery,
    qpsk_soft_posterior,
)


def _sample_random_two_sym_indices(bsz: int, device: torch.device) -> torch.Tensor:
    """Sample 2 distinct OFDM symbol indices in 0..13 per batch element -> [B, 2] long."""
    # Vectorized sampling without replacement
    scores = torch.rand((bsz, NUM_SYMBOLS), device=device)
    idx = torch.topk(scores, k=2, dim=-1).indices
    idx, _ = torch.sort(idx, dim=-1)
    return idx


def _sym_indices_to_mask(sym_idx: torch.Tensor) -> torch.Tensor:
    """[B, 2] long -> [B, 14, 72] float32 binary mask."""
    bsz = sym_idx.shape[0]
    m = torch.zeros((bsz, NUM_SYMBOLS), device=sym_idx.device, dtype=torch.float32)
    m.scatter_(1, sym_idx, 1.0)
    return m.unsqueeze(-1).expand(bsz, NUM_SYMBOLS, NUM_SUBCARRIERS)


def _pilot_mask_tensor(bsz: int, device: torch.device) -> torch.Tensor:
    m = torch.zeros((bsz, NUM_SYMBOLS, NUM_SUBCARRIERS), device=device, dtype=torch.float32)
    for s in PILOT_SYM_INDICES:
        m[:, s, :] = 1.0
    return m


# ---------------------------------------------------------------------------
# Offline Pretraining (Stage F)
# ---------------------------------------------------------------------------

def pretrain_channelmae(
    model: ChannelMAEReplica,
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    x_train: torch.Tensor,
    pilots: torch.Tensor,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda",
    masked_only_aux: bool = False,
) -> Dict[str, List[float]]:
    """Offline pretraining for ChannelMAEReplica matching official pretrain_recon_mae.py."""
    dev = torch.device(device)
    model = model.to(dev)
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-5)

    p_dev = pilots.to(dev)
    h_tr_d = h_train.to(dev)
    y_tr_d = y_train.to(dev)
    x_tr_d = x_train.to(dev)
    h_val_d = h_val.to(dev)
    y_val_d = y_val.to(dev)
    n_tr = h_tr_d.shape[0]
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    hist = {"train_loss": [], "val_mse": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        tr_losses = []
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_d[idx]
            yb = y_tr_d[idx]
            xb = x_tr_d[idx]
            bsz = hb.shape[0]

            hp = extract_pilot_ls(yb, p_dev)
            # Aux input: R = Y / X at 2 random symbols (offline X is known, exact paper Eq. 4)
            r_full = yb / xb
            sym_idx = _sample_random_two_sym_indices(bsz, dev)
            b_arange = torch.arange(bsz, device=dev)
            r_2sym = torch.stack(
                [r_full[b_arange, sym_idx[:, 0], :], r_full[b_arange, sym_idx[:, 1], :]], dim=1
            )

            opt.zero_grad(set_to_none=True)
            h_pred = model.main_branch(hp)
            r_pred = model.aux_branch(r_2sym, sym_idx)

            loss_main = complex_mse_torch(hb, h_pred)
            if masked_only_aux:
                m_obs = _sym_indices_to_mask(sym_idx)
                m_tgt = 1.0 - m_obs
                diff = r_full - r_pred
                loss_aux = torch.sum((diff.real.square() + diff.imag.square()) * m_tgt) / torch.clamp(
                    m_tgt.sum(), min=1.0
                )
            else:
                loss_aux = complex_mse_torch(r_full, r_pred)

            loss = loss_main + loss_aux
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_mses = []
            for s in range(0, h_val_d.shape[0], 256):
                hb = h_val_d[s : s + 256]
                yb = y_val_d[s : s + 256]
                hp = extract_pilot_ls(yb, p_dev)
                val_mses.append(float(complex_mse_torch(hb, model.main_branch(hp)).item()))
            val_mse = float(np.mean(val_mses))

        sched.step(val_mse)
        hist["train_loss"].append(float(np.mean(tr_losses)))
        hist["val_mse"].append(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f"    [ChannelMAE ep {ep+1:3d}/{epochs}] train_loss={hist['train_loss'][-1]:.5f} val_mse={val_mse:.5f}")

    model.load_state_dict(best_state)
    return hist


def pretrain_unified_net(
    model: UnifiedDelayDopplerNet,
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    x_train: torch.Tensor,
    snr_train: torch.Tensor,
    pilots: torch.Tensor,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
    snr_val: torch.Tensor,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2e-3,
    device: str = "cuda",
    multi_snr_aug: bool = True,
) -> Dict[str, List[float]]:
    """Offline pretraining for UnifiedDelayDopplerNet with mixed pilot+random-2-symbol masks & SNR aug."""
    dev = torch.device(device)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    p_dev = pilots.to(dev)
    h_tr_d = h_train.to(dev)
    y_tr_d = y_train.to(dev)
    x_tr_d = x_train.to(dev)
    snr_tr_d = snr_train.to(dev)
    h_val_d = h_val.to(dev)
    y_val_d = y_val.to(dev)
    snr_val_d = snr_val.to(dev)
    n_tr = h_tr_d.shape[0]
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    hist = {"train_loss": [], "val_mse": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        tr_losses = []
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_d[idx]
            yb = y_tr_d[idx]
            xb = x_tr_d[idx]
            snrb = snr_tr_d[idx]
            bsz = hb.shape[0]

            # Build full-frame noisy observation R = Y / X (offline X known)
            r_full = yb / xb
            nv = torch.pow(10.0, -snrb / 10.0)

            # Optional synthetic noise injection down to 0 dB so model covers 0-22 dB!
            if multi_snr_aug:
                # 50% keep original SNR (10-22 dB), 50% inject extra noise to cover 0-12 dB
                inject_flag = (torch.rand((bsz,), device=dev) < 0.5)
                target_snr = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
                target_nv = torch.pow(10.0, -target_snr / 10.0)
                extra_nv = torch.where(inject_flag, torch.clamp(target_nv - nv, min=0.0), torch.zeros_like(nv))
                if (extra_nv > 0).any():
                    std = torch.sqrt(extra_nv / 2.0).view(bsz, 1, 1)
                    z = torch.complex(
                        torch.randn(r_full.shape, device=dev) * std,
                        torch.randn(r_full.shape, device=dev) * std,
                    )
                    r_full = r_full + z
                    nv = nv + extra_nv

            # 50% exact pilot mask [3, 10], 50% random 2-symbol mask (aligns main & online SSL!)
            use_pilot = torch.rand((bsz,), device=dev) < 0.5
            sym_idx = _sample_random_two_sym_indices(bsz, dev)
            sym_idx[use_pilot, 0] = PILOT_SYM_INDICES[0]
            sym_idx[use_pilot, 1] = PILOT_SYM_INDICES[1]
            mask = _sym_indices_to_mask(sym_idx)

            opt.zero_grad(set_to_none=True)
            h_pred = model(r_full, mask, nv)
            loss = complex_mse_torch(hb, h_pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_losses.append(float(loss.item()))

        sched.step()
        model.eval()
        with torch.no_grad():
            val_mses = []
            for s in range(0, h_val_d.shape[0], 256):
                hb = h_val_d[s : s + 256]
                yb = y_val_d[s : s + 256]
                snrb = snr_val_d[s : s + 256]
                nv = torch.pow(10.0, -snrb / 10.0)
                hp = extract_pilot_ls(yb, p_dev)
                h_obs = torch.zeros_like(hb)
                h_obs[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
                h_obs[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
                mask = _pilot_mask_tensor(hb.shape[0], dev)
                val_mses.append(float(complex_mse_torch(hb, model(h_obs, mask, nv)).item()))
            val_mse = float(np.mean(val_mses))

        hist["train_loss"].append(float(np.mean(tr_losses)))
        hist["val_mse"].append(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f"    [UnifiedDD ep {ep+1:3d}/{epochs}] train_loss={hist['train_loss'][-1]:.5f} val_mse={val_mse:.5f}")

    model.load_state_dict(best_state)
    return hist


# ---------------------------------------------------------------------------
# Online Adaptation Runners (Strictly Causal!)
# ---------------------------------------------------------------------------

def run_online_channelmae(
    model: ChannelMAEReplica,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    x_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    lr: float = 5e-4,
    aug_times: int = 5,
    encoder_only: bool = True,
    masked_only_loss: bool = False,
    soft_conf_weight: bool = False,
    snr_gate_db: float = 5.0,
    device: str = "cuda",
) -> Dict:
    """Strictly causal online TTT for ChannelMAE (both exact paper replica & surgical ablations)."""
    dev = torch.device(device)
    model = copy.deepcopy(model).to(dev)
    model.set_ttt_mode(encoder_only=encoder_only)
    if not encoder_only:
        # Unlock all params (including main_decoder if testing full-model)
        for p in model.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    p_dev = pilots.to(dev)
    data_mask = torch.ones((NUM_SYMBOLS, NUM_SUBCARRIERS), device=dev, dtype=torch.bool)
    for s in PILOT_SYM_INDICES:
        data_mask[s, :] = False

    n = y_stream.shape[0]
    batch_mses: List[float] = []
    batch_sers: List[float] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        xb = x_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        nv = torch.pow(10.0, -snrb / 10.0)
        bsz = yb.shape[0]
        hp = extract_pilot_ls(yb, p_dev)

        # 1. Causal pre-update prediction & metric logging (NO grads, NO labels seen)
        model.eval()
        with torch.no_grad():
            h_pre = model.main_branch(hp)
            batch_mses.append(float(complex_mse_torch(hb, h_pre).item()))

            # 2. Online symbol recovery (uncoded QPSK)
            x_hat, conf = qpsk_hard_recovery(yb, h_pre, p_dev, nv)
            batch_sers.append(qpsk_ser_torch(xb, x_hat, data_mask))

        # Threshold filter (ChannelMAE skips frames with SNR <= 5 dB; optional gate)
        keep = snrb > snr_gate_db
        if keep.sum().item() == 0:
            continue
        yb_k = yb[keep]
        x_hat_k = x_hat[keep]
        conf_k = conf[keep]
        bk = yb_k.shape[0]

        # 3. Online augmentation (A random 2-symbol masks per frame)
        r_full = (yb_k / x_hat_k).repeat_interleave(aug_times, dim=0)
        conf_rep = conf_k.repeat_interleave(aug_times, dim=0)
        ba = r_full.shape[0]
        sym_idx = _sample_random_two_sym_indices(ba, dev)
        b_ar = torch.arange(ba, device=dev)
        r_2sym = torch.stack(
            [r_full[b_ar, sym_idx[:, 0], :], r_full[b_ar, sym_idx[:, 1], :]], dim=1
        )

        # 4. One-step online update
        model.train()
        opt.zero_grad(set_to_none=True)
        r_pred = model.aux_branch(r_2sym, sym_idx)
        diff_sq = (r_full - r_pred).real.square() + (r_full - r_pred).imag.square()

        if masked_only_loss:
            w = 1.0 - _sym_indices_to_mask(sym_idx)
        else:
            w = torch.ones_like(diff_sq)
        if soft_conf_weight:
            w = w * conf_rep.square()
        loss = torch.sum(diff_sq * w) / torch.clamp(w.sum(), min=1.0)
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    model.eval()
    return {
        "model": model,
        "batch_mses": batch_mses,
        "batch_sers": batch_sers,
        "elapsed_sec": elapsed,
        "summary": summarize_online_curve(batch_mses),
    }


def run_online_unified_n2n(
    model: UnifiedDelayDopplerNet,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    x_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    lr: float = 5e-4,
    aug_times: int = 4,
    replay_capacity: int = 256,
    replay_batch: int = 32,
    multi_snr_inject: bool = True,
    soft_conf_power: float = 2.0,
    ema_decay: float = 0.96,
    blind_snr: bool = False,
    grad_steps_per_batch: int = 1,
    device: str = "cuda",
) -> Dict:
    """Strictly causal online Noise2Noise adaptation for UnifiedDelayDopplerNet (Track 1 Pilot-Only).

    Key Innovations:
      - Unified single-branch model: ALL parameters update directly on channel completion!
      - Strictly disjoint masked-only Noise2Noise loss (target noise _|_ input noise)!
      - Confidence-weighted soft-QPSK targets (no hard 5 dB cutoff needed; works at 0 & 5 dB!)
      - Multi-SNR synthetic input noise injection (preserves 0-5 dB accuracy during 10-15 dB adaptation!)
      - Compact FIFO ring buffer (<=256 frames, ~2 MB) + EMA evaluation weights for stability!
    """
    dev = torch.device(device)
    model = copy.deepcopy(model).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    p_dev = pilots.to(dev)
    data_mask = torch.ones((NUM_SYMBOLS, NUM_SUBCARRIERS), device=dev, dtype=torch.bool)
    for s in PILOT_SYM_INDICES:
        data_mask[s, :] = False

    # Compact FIFO ring buffer storing ONLY legal (r_full, conf, nv)
    buf_r: List[torch.Tensor] = []
    buf_c: List[torch.Tensor] = []
    buf_nv: List[torch.Tensor] = []
    buf_count = 0

    n = y_stream.shape[0]
    batch_mses: List[float] = []
    batch_sers: List[float] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        xb = x_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        bsz = yb.shape[0]
        hp = extract_pilot_ls(yb, p_dev)
        nv = estimate_noise_var_from_pilots(hp) if blind_snr else torch.pow(10.0, -snrb / 10.0)

        # 1. Causal pre-update prediction using EMA model (strictly Pilot-Only!)
        ema_model.eval()
        with torch.no_grad():
            h_obs_p = torch.zeros_like(yb)
            h_obs_p[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            h_obs_p[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            pmask = _pilot_mask_tensor(bsz, dev)
            h_pre = ema_model(h_obs_p, pmask, nv)
            batch_mses.append(float(complex_mse_torch(hb, h_pre).item()))

            # 2. Soft QPSK recovery
            x_bar, v_x, conf = qpsk_soft_posterior(yb, h_pre, p_dev, nv)
            x_hard, _ = qpsk_hard_recovery(yb, h_pre, p_dev, nv)
            batch_sers.append(qpsk_ser_torch(xb, x_hard, data_mask))

            # Construct pseudo-channel observation using hard symbols at high conf, soft-damped at low conf
            # Note: y * conj(x_hard) has exact unit-modulus division (no amplitude bias when correct!)
            r_cur = yb * torch.conj(x_hard)
            for k, s_i in enumerate(PILOT_SYM_INDICES):
                r_cur[:, s_i, :] = hp[:, k, :]
                conf[:, s_i, :] = 1.0

        # Push to compact ring buffer
        if replay_capacity > 0:
            buf_r.append(r_cur.detach())
            buf_c.append(conf.detach())
            buf_nv.append(nv.detach())
            buf_count += bsz
            while buf_count > replay_capacity and len(buf_r) > 1:
                removed = buf_r.pop(0)
                buf_c.pop(0)
                buf_nv.pop(0)
                buf_count -= removed.shape[0]

        # 3. Online N2N optimization step(s)
        model.train()
        for _ in range(grad_steps_per_batch):
            if replay_capacity > 0 and buf_count > bsz and replay_batch > 0:
                all_r = torch.cat(buf_r, dim=0)
                all_c = torch.cat(buf_c, dim=0)
                all_nv = torch.cat(buf_nv, dim=0)
                r_idx = torch.randint(0, all_r.shape[0], (min(replay_batch, all_r.shape[0]),), device=dev)
                r_use = torch.cat([r_cur, all_r[r_idx]], dim=0)
                c_use = torch.cat([conf, all_c[r_idx]], dim=0)
                nv_use = torch.cat([nv, all_nv[r_idx]], dim=0)
            else:
                r_use, c_use, nv_use = r_cur, conf, nv

            # Augment with random 2-symbol masks + always include 1 exact pilot-mask view!
            r_rep = r_use.repeat_interleave(aug_times, dim=0)
            c_rep = c_use.repeat_interleave(aug_times, dim=0)
            nv_rep = nv_use.repeat_interleave(aug_times, dim=0)
            ba = r_rep.shape[0]

            sym_idx = _sample_random_two_sym_indices(ba, dev)
            # First augmentation slot for every sample uses EXACT pilot positions [3, 10]!
            # This gives direct zero-mask-gap Noise2Noise supervision on data symbols from exact pilots!
            sym_idx[0::aug_times, 0] = PILOT_SYM_INDICES[0]
            sym_idx[0::aug_times, 1] = PILOT_SYM_INDICES[1]
            m_obs = _sym_indices_to_mask(sym_idx)
            m_tgt = 1.0 - m_obs  # STRICTLY DISJOINT from input!

            # Multi-SNR synthetic input noise injection (ONLY on input, NEVER on target!)
            r_in = r_rep
            nv_in = nv_rep
            if multi_snr_inject:
                inj_mask = (torch.rand((ba,), device=dev) < 0.45)
                syn_snr = torch.empty((ba,), device=dev).uniform_(0.0, 12.0)
                syn_nv = torch.pow(10.0, -syn_snr / 10.0)
                add_nv = torch.where(inj_mask, torch.clamp(syn_nv - nv_rep, min=0.0), torch.zeros_like(nv_rep))
                if (add_nv > 0).any():
                    std = torch.sqrt(add_nv / 2.0).view(ba, 1, 1)
                    z = torch.complex(
                        torch.randn(r_in.shape, device=dev) * std,
                        torch.randn(r_in.shape, device=dev) * std,
                    )
                    r_in = r_in + z
                    nv_in = nv_in + add_nv

            opt.zero_grad(set_to_none=True)
            h_pred = model(r_in, m_obs, nv_in)
            diff_sq = (r_rep - h_pred).real.square() + (r_rep - h_pred).imag.square()

            # Confidence-weighted strictly-masked Noise2Noise loss
            # Also weight by input confidence so corrupted input symbols don't poison predictions
            in_sym_conf = torch.sum(c_rep * m_obs, dim=(1, 2)) / torch.clamp(m_obs.sum(dim=(1, 2)), min=1.0)
            w = m_tgt * torch.pow(c_rep, soft_conf_power) * torch.pow(in_sym_conf, 2.0).view(ba, 1, 1)
            loss = torch.sum(diff_sq * w) / torch.clamp(w.sum(), min=1e-4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            # Update EMA weights
            with torch.no_grad():
                for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                    p_e.data.mul_(ema_decay).add_(p_m.data, alpha=1.0 - ema_decay)

    elapsed = time.perf_counter() - t0
    ema_model.eval()
    return {
        "model": ema_model,
        "raw_model": model,
        "batch_mses": batch_mses,
        "batch_sers": batch_sers,
        "elapsed_sec": elapsed,
        "summary": summarize_online_curve(batch_mses),
    }


def run_online_lmmse_system(
    lmmse: OnlineSelfSupervisedLMMSE,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    x_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    track2_em: Optional[OnlineSoftEMEstimator] = None,
    bootstrap_with_em: bool = False,
) -> Dict:
    """Strictly causal online adaptation of OnlineSelfSupervisedLMMSE (Track 1) and optional Soft-EM (Track 2)."""
    dev = lmmse.device
    p_dev = pilots.to(dev)
    data_mask = torch.ones((NUM_SYMBOLS, NUM_SUBCARRIERS), device=dev, dtype=torch.bool)
    for s in PILOT_SYM_INDICES:
        data_mask[s, :] = False

    n = y_stream.shape[0]
    batch_mses_t1: List[float] = []
    batch_mses_t2: List[float] = []
    batch_sers: List[float] = []
    drift_scores: List[float] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        xb = x_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        nv = None if lmmse.cfg.blind_snr else torch.pow(10.0, -snrb / 10.0)

        # 1. Causal Track 1 (Pilot-Only) prediction BEFORE update
        h_pre_t1 = lmmse.predict_pilot_only(yb, p_dev, nv)
        batch_mses_t1.append(float(complex_mse_torch(hb, h_pre_t1).item()))

        # 2. Optional Track 2 (Full-Frame Soft-EM) prediction BEFORE update
        h_for_update = h_pre_t1
        if track2_em is not None:
            h_pre_t2 = track2_em.predict(yb, p_dev, nv, h_init=h_pre_t1)
            batch_mses_t2.append(float(complex_mse_torch(hb, h_pre_t2).item()))
            if bootstrap_with_em:
                h_for_update = h_pre_t2

        nv_for_ser = estimate_noise_var_from_pilots(extract_pilot_ls(yb, p_dev)) if nv is None else nv
        x_hard, _ = qpsk_hard_recovery(yb, h_for_update, p_dev, nv_for_ser)
        batch_sers.append(qpsk_ser_torch(xb, x_hard, data_mask))

        # 3. Causal label-free covariance update
        info = lmmse.update_online_batch(yb, p_dev, nv, h_pred_pre=h_for_update)
        drift_scores.append(info["drift_score"])

    elapsed = time.perf_counter() - t0
    return {
        "lmmse": lmmse,
        "batch_mses": batch_mses_t1,
        "batch_mses_t2": batch_mses_t2,
        "batch_sers": batch_sers,
        "drift_scores": drift_scores,
        "elapsed_sec": elapsed,
        "summary": summarize_online_curve(batch_mses_t1),
        "summary_t2": summarize_online_curve(batch_mses_t2) if batch_mses_t2 else {},
    }


def run_online_hybrid_lmmse_neural(
    lmmse: OnlineSelfSupervisedLMMSE,
    refiner: HybridDelayDopplerRefiner,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    x_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    lr: float = 5e-4,
    replay_capacity: int = 256,
    replay_batch: int = 32,
    multi_snr_inject: bool = True,
    ema_decay: float = 0.96,
    bootstrap_em: Optional[OnlineSoftEMEstimator] = None,
    device: str = "cuda",
) -> Dict:
    """Cross-Stage Joint System (Track 1 Pilot-Only): Online Empirical Bayes LMMSE + Online Delay-Doppler Neural Refiner!

    Co-adapts BOTH the analytical online covariance LMMSE AND the non-linear sparse-multipath
    neural residual refiner causally online!
    - Base predictor: h_base = OnlineSelfSupervisedLMMSE(H_p, sigma2)
    - Residual refiner: h_final = h_base + refiner(h_base, H_p_grid, pilot_mask, sigma2)
    - Online self-supervision of refiner:
        Uses exact pilot mask [3, 10] -> disjoint data symbols Noise2Noise (ZERO mask gap!)
        PLUS multi-SNR synthetic input noise injection (0-12 dB) so refiner stays calibrated
        across ALL SNRs (0-20 dB)!
    """
    dev = torch.device(device)
    refiner = copy.deepcopy(refiner).to(dev)
    ema_refiner = copy.deepcopy(refiner).to(dev)
    for p in ema_refiner.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(refiner.parameters(), lr=lr, weight_decay=1e-4)

    p_dev = pilots.to(dev)
    data_mask = torch.ones((NUM_SYMBOLS, NUM_SUBCARRIERS), device=dev, dtype=torch.bool)
    for s in PILOT_SYM_INDICES:
        data_mask[s, :] = False

    buf_hp: List[torch.Tensor] = []
    buf_r: List[torch.Tensor] = []
    buf_c: List[torch.Tensor] = []
    buf_nv: List[torch.Tensor] = []
    buf_count = 0

    n = y_stream.shape[0]
    batch_mses: List[float] = []
    batch_mses_base: List[float] = []
    batch_sers: List[float] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        xb = x_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        bsz = yb.shape[0]
        hp = extract_pilot_ls(yb, p_dev)
        nv = estimate_noise_var_from_pilots(hp) if lmmse.cfg.blind_snr else torch.pow(10.0, -snrb / 10.0)

        # 1. Causal pre-update prediction (Track 1: Pilot-Only!)
        ema_refiner.eval()
        with torch.no_grad():
            h_base = lmmse.predict_pilot_only(yb, p_dev, nv)
            h_obs_p = torch.zeros_like(yb)
            h_obs_p[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            h_obs_p[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            pmask = _pilot_mask_tensor(bsz, dev)
            h_pre = ema_refiner(h_base, h_obs_p, pmask, nv)

            batch_mses_base.append(float(complex_mse_torch(hb, h_base).item()))
            batch_mses.append(float(complex_mse_torch(hb, h_pre).item()))

            # Optionally bootstrap symbol recovery with Soft-EM for cleaner online targets
            h_rec_src = bootstrap_em.predict(yb, p_dev, nv, h_init=h_pre) if bootstrap_em is not None else h_pre
            _, _, conf = qpsk_soft_posterior(yb, h_rec_src, p_dev, nv)
            x_hard, _ = qpsk_hard_recovery(yb, h_rec_src, p_dev, nv)
            batch_sers.append(qpsk_ser_torch(xb, x_hard, data_mask))

            r_cur = yb * torch.conj(x_hard)
            for k, s_i in enumerate(PILOT_SYM_INDICES):
                r_cur[:, s_i, :] = hp[:, k, :]
                conf[:, s_i, :] = 1.0

        # 2. Update analytical OnlineSelfSupervisedLMMSE first
        lmmse.update_online_batch(yb, p_dev, nv, h_pred_pre=h_rec_src)

        # 3. Push to compact replay buffer
        if replay_capacity > 0:
            buf_hp.append(hp.detach())
            buf_r.append(r_cur.detach())
            buf_c.append(conf.detach())
            buf_nv.append(nv.detach())
            buf_count += bsz
            while buf_count > replay_capacity and len(buf_r) > 1:
                rem = buf_r.pop(0)
                buf_hp.pop(0)
                buf_c.pop(0)
                buf_nv.pop(0)
                buf_count -= rem.shape[0]

        # 4. Update non-linear residual refiner via exact pilot-to-data Noise2Noise + multi-SNR noise aug!
        if replay_capacity > 0 and buf_count > bsz and replay_batch > 0:
            all_hp = torch.cat(buf_hp, dim=0)
            all_r = torch.cat(buf_r, dim=0)
            all_c = torch.cat(buf_c, dim=0)
            all_nv = torch.cat(buf_nv, dim=0)
            r_idx = torch.randint(0, all_r.shape[0], (min(replay_batch, all_r.shape[0]),), device=dev)
            hp_use = torch.cat([hp, all_hp[r_idx]], dim=0)
            r_use = torch.cat([r_cur, all_r[r_idx]], dim=0)
            c_use = torch.cat([conf, all_c[r_idx]], dim=0)
            nv_use = torch.cat([nv, all_nv[r_idx]], dim=0)
        else:
            hp_use, r_use, c_use, nv_use = hp, r_cur, conf, nv

        # Create 2 views: original SNR + synthetic noisy SNR (0-12 dB) ONLY on pilot input!
        if multi_snr_inject:
            hp_rep = torch.cat([hp_use, hp_use], dim=0)
            r_rep = torch.cat([r_use, r_use], dim=0)
            c_rep = torch.cat([c_use, c_use], dim=0)
            nv_rep = torch.cat([nv_use, nv_use], dim=0)
            half = hp_use.shape[0]
            syn_snr = torch.empty((half,), device=dev).uniform_(0.0, 12.0)
            syn_nv = torch.pow(10.0, -syn_snr / 10.0)
            add_nv = torch.clamp(syn_nv - nv_use, min=0.0)
            std = torch.sqrt(add_nv / 2.0).view(half, 1, 1)
            z = torch.complex(
                torch.randn(hp_use.shape, device=dev) * std,
                torch.randn(hp_use.shape, device=dev) * std,
            )
            hp_in = torch.cat([hp_use, hp_use + z], dim=0)
            nv_in = torch.cat([nv_use, nv_use + add_nv], dim=0)
        else:
            hp_in, r_rep, c_rep, nv_in = hp_use, r_use, c_use, nv_use

        ba = hp_in.shape[0]
        with torch.no_grad():
            r_hp_mat, r_pp_mat = lmmse.get_effective_covariances()
            from .baselines import apply_joint_lmmse_batched
            h_base_in = apply_joint_lmmse_batched(hp_in, r_hp_mat, r_pp_mat, nv_in)

        h_obs_in = torch.zeros_like(r_rep)
        h_obs_in[:, PILOT_SYM_INDICES[0], :] = hp_in[:, 0, :]
        h_obs_in[:, PILOT_SYM_INDICES[1], :] = hp_in[:, 1, :]
        pmask_in = _pilot_mask_tensor(ba, dev)
        m_data = 1.0 - pmask_in  # Strictly disjoint data symbols!

        refiner.train()
        opt.zero_grad(set_to_none=True)
        h_pred = refiner(h_base_in, h_obs_in, pmask_in, nv_in)
        diff_sq = (r_rep - h_pred).real.square() + (r_rep - h_pred).imag.square()
        # Data-symbol Noise2Noise loss (exact noise independence!)
        w_data = m_data * c_rep.square()
        loss_data = torch.sum(diff_sq * w_data) / torch.clamp(w_data.sum(), min=1e-4)
        # Small L2 anchor on pilot positions toward h_base (prevents drift on pilot symbols!)
        delta_p = (h_pred - h_base_in) * pmask_in.to(torch.complex64)
        loss_reg = 0.05 * torch.mean(delta_p.real.square() + delta_p.imag.square())
        loss = loss_data + loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
        opt.step()

        with torch.no_grad():
            for p_e, p_m in zip(ema_refiner.parameters(), refiner.parameters()):
                p_e.data.mul_(ema_decay).add_(p_m.data, alpha=1.0 - ema_decay)

    elapsed = time.perf_counter() - t0
    ema_refiner.eval()
    return {
        "lmmse": lmmse,
        "refiner": ema_refiner,
        "batch_mses": batch_mses,
        "batch_mses_base": batch_mses_base,
        "batch_sers": batch_sers,
        "elapsed_sec": elapsed,
        "summary": summarize_online_curve(batch_mses),
    }
