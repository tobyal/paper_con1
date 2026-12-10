"""Paper Supplementary Experiment E3 (Task-Aligned Learning, corresponds to Seed Paper Fig. 8-9).

Compares 3 learning paradigms under the EXACT SAME UnifiedDDNetV2 backbone, EXACT SAME
pretrained initialization, EXACT SAME online supervision source (T2-refined R_T2), and
identical update budget:

  1. Auxiliary Learning : Independent MAE-style auxiliary branch (pretrained offline with shared
                          encoder frozen so all 3 methods share IDENTICAL t=0 init) reconstructs
                          50%-patch-masked pseudo-channels online, updating ONLY the shared encoder
                          (stem + snr_mlp + blocks[0..2]) + aux_head while main_head stays FROZEN.
  2. Direct Learning    : Direct pilot-to-frame reconstruction objective through main_head,
                          updating ONLY the exact same shared encoder (main_head FROZEN).
  3. Unified Learning   : Direct pilot-to-frame reconstruction objective through main_head,
                          updating the ENTIRE estimator (shared encoder + main_head) end-to-end.

Plus Masking Strategy Ablation (on Unified Learning):
  - FixedPilotMask          : Always observe only [3, 10] pilots -> predict 12 data symbols
  - Random2SymMask          : Random 2-symbol masked N2N (no synthetic SNR noise injection)
  - Random2SymMask + SNRInj : Full Unified Learning (random 2-symbol masked N2N + 0-12 dB noise inj)

Evaluated on RT4 -> RT2 and UMa -> UMi across 3 seeds [42, 100, 2026], reporting BOTH T1
and T2 (fixed num_em_iters=2) performance and causal online curves.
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
import torch.nn as nn
import torch.nn.functional as F

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch, complex_to_ri, ri_to_complex
from channel_adapt.online_trainers import _pilot_mask_tensor, _sample_random_two_sym_indices, _sym_indices_to_mask
from channel_adapt.qam_and_simo import qam_soft_posterior
from channel_adapt.round2_models import FiLM2DDelayDopplerBlock, FullFrameNeuralEMNet, UnifiedDDNetV2, exact_two_symbol_linear_interp

FIXED_EM_ITERS = 2


class AuxiliaryMAEHead(nn.Module):
    """Independent 2-block Delay-Doppler MAE auxiliary decoder attached to UnifiedDDNetV2's shared encoder."""

    def __init__(self, channels: int = 36, snr_dim: int = 36):
        super().__init__()
        self.blocks = nn.ModuleList([FiLM2DDelayDopplerBlock(channels, snr_dim) for _ in range(2)])
        self.norm = nn.GroupNorm(4, channels)
        self.head = nn.Conv2d(channels, 2, kernel_size=(3, 3), padding=(1, 1))

    def forward(self, feat: torch.Tensor, snr_emb: torch.Tensor, h_base: torch.Tensor) -> torch.Tensor:
        x = feat
        for blk in self.blocks:
            x = blk(x, snr_emb)
        delta = self.head(F.gelu(self.norm(x)))
        return h_base + ri_to_complex(delta)


def encode_shared(model: UnifiedDDNetV2, h_obs_complex: torch.Tensor, mask: torch.Tensor, noise_var: torch.Tensor | float, use_linear_interp: bool = True):
    """Run UnifiedDDNetV2's shared encoder (stem + snr_mlp + blocks[0..2])."""
    bsz = h_obs_complex.shape[0]
    device = h_obs_complex.device
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0).expand(bsz, -1, -1)
    h_masked = h_obs_complex * m.to(torch.complex64)
    if use_linear_interp:
        h_base = exact_two_symbol_linear_interp(h_masked, m)
    else:
        # For arbitrary 2D MAE patch masks: simple zero-fill baseline
        h_base = h_masked
    mag_base = torch.sqrt(h_base.real.square() + h_base.imag.square() + 1e-6).unsqueeze(1)
    if isinstance(noise_var, (int, float)):
        nv = torch.full((bsz, 1), float(noise_var), device=device, dtype=torch.float32)
    else:
        nv = noise_var.reshape(bsz, 1).to(device=device, dtype=torch.float32)
    log_nv = torch.log10(torch.clamp(nv, min=1e-4, max=10.0))
    snr_emb = model.snr_mlp(log_nv)
    coord = model.sym_coord.expand(bsz, -1, -1, -1)
    x = torch.cat([complex_to_ri(h_masked), complex_to_ri(h_base), mag_base, m.unsqueeze(1), coord], dim=1)
    feat = model.stem(x)
    for i in range(3):
        feat = model.blocks[i](feat, snr_emb)
    return feat, snr_emb, h_base


def decode_main(model: UnifiedDDNetV2, feat: torch.Tensor, snr_emb: torch.Tensor, h_base: torch.Tensor) -> torch.Tensor:
    x = feat
    for i in range(3, len(model.blocks)):
        x = model.blocks[i](x, snr_emb)
    delta = model.head(F.gelu(model.head_norm(x)))
    return h_base + ri_to_complex(delta)


def sample_mae_patch_mask(bsz: int, device: torch.device, mask_ratio: float = 0.5) -> torch.Tensor:
    """Sample 2D MAE patch mask (patch 2x4 over 14x72 -> 7x18 patches), returning 1=observed, 0=masked."""
    p_h, p_w = 7, 18
    keep = (torch.rand((bsz, p_h, p_w), device=device) >= mask_ratio).float()
    # Ensure at least one patch observed
    keep[:, 0, 0] = 1.0
    m = keep.repeat_interleave(2, dim=1).repeat_interleave(4, dim=2)  # [B, 14, 72]
    return m


def pretrain_aux_head_offline(
    t1_base: UnifiedDDNetV2,
    tr_data: Dict[str, np.ndarray],
    device: str = "cuda",
    epochs: int = 25,
    batch_size: int = 128,
) -> AuxiliaryMAEHead:
    """Pretrain the MAE auxiliary head offline on source data with shared encoder frozen."""
    dev = torch.device(device)
    t1_frozen = copy.deepcopy(t1_base).to(dev).eval()
    for p in t1_frozen.parameters():
        p.requires_grad = False

    aux = AuxiliaryMAEHead(channels=36, snr_dim=36).to(dev)
    opt = torch.optim.AdamW(aux.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    h_all = torch.from_numpy(tr_data["h"]).to(dev)
    s_all = torch.from_numpy(tr_data["snr_db"]).to(dev)
    n_tot = h_all.shape[0]
    n_val = min(1500, n_tot // 10)
    h_tr, s_tr = h_all[:-n_val], s_all[:-n_val]
    h_va, s_va = h_all[-n_val:], s_all[-n_val:]

    best_v, best_st = 1e9, None
    for ep in range(epochs):
        aux.train()
        perm = torch.randperm(h_tr.shape[0], device=dev)
        for st in range(0, h_tr.shape[0], batch_size):
            idx = perm[st : st + batch_size]
            hb = h_tr[idx]
            nv = torch.pow(10.0, -s_tr[idx] / 10.0)
            bsz = hb.shape[0]
            std = torch.sqrt(nv / 2.0).view(bsz, 1, 1)
            h_noisy = hb + torch.complex(torch.randn(hb.shape, device=dev) * std, torch.randn(hb.shape, device=dev) * std)
            m_obs = sample_mae_patch_mask(bsz, dev, mask_ratio=0.5)
            m_tgt = 1.0 - m_obs
            with torch.no_grad():
                feat, snr_emb, h_base = encode_shared(t1_frozen, h_noisy, m_obs, nv, use_linear_interp=False)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = aux(feat, snr_emb, h_base)
                diff = (hb - pred).real.square() + (hb - pred).imag.square()
                loss = torch.sum(diff * m_tgt) / torch.clamp(m_tgt.sum(), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aux.parameters(), 2.0)
            opt.step()
        sch.step()
        aux.eval()
        with torch.no_grad():
            nv_v = torch.pow(10.0, -s_va / 10.0)
            std_v = torch.sqrt(nv_v / 2.0).view(-1, 1, 1)
            hn_v = h_va + torch.complex(torch.randn(h_va.shape, device=dev) * std_v, torch.randn(h_va.shape, device=dev) * std_v)
            m_v = sample_mae_patch_mask(h_va.shape[0], dev, mask_ratio=0.5)
            fv, sv, bv = encode_shared(t1_frozen, hn_v, m_v, nv_v, use_linear_interp=False)
            pv = aux(fv, sv, bv)
            diff_v = (h_va - pv).real.square() + (h_va - pv).imag.square()
            vm = float((torch.sum(diff_v * (1.0 - m_v)) / torch.clamp((1.0 - m_v).sum(), min=1.0)).item())
        if vm < best_v:
            best_v, best_st = vm, copy.deepcopy(aux.state_dict())
    aux.load_state_dict(best_st)
    aux.eval()
    print(f"    Pretrained MAE AuxHead offline (best masked val MSE = {best_v:.5f})")
    return aux


def shared_encoder_params(model: UnifiedDDNetV2) -> List[nn.Parameter]:
    params = list(model.stem.parameters()) + list(model.snr_mlp.parameters())
    for i in range(3):
        params += list(model.blocks[i].parameters())
    return params


def run_e3_online_mode(
    mode: str,
    t1_base: UnifiedDDNetV2,
    t2_base: FullFrameNeuralEMNet,
    aux_base: AuxiliaryMAEHead,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    device: str = "cuda",
) -> Dict:
    """Controlled E3 online adaptation comparing Auxiliary, Direct (shared-only), and Unified (full)."""
    dev = torch.device(device)
    t1 = copy.deepcopy(t1_base).to(dev)
    t2 = copy.deepcopy(t2_base).to(dev).eval()
    ema_t1 = copy.deepcopy(t1).to(dev).eval()
    aux = copy.deepcopy(aux_base).to(dev)
    for p in list(t2.parameters()) + list(ema_t1.parameters()):
        p.requires_grad = False

    if mode == "Auxiliary_Learning":
        for p in t1.parameters():
            p.requires_grad = False
        sh_params = shared_encoder_params(t1)
        for p in sh_params:
            p.requires_grad = True
        opt_params = sh_params + list(aux.parameters())
    elif mode == "Direct_Learning":
        for p in t1.parameters():
            p.requires_grad = False
        sh_params = shared_encoder_params(t1)
        for p in sh_params:
            p.requires_grad = True
        opt_params = sh_params
    elif mode in ("Unified_Learning", "Unified_FixedPilot", "Unified_Random2_NoSNR"):
        for p in t1.parameters():
            p.requires_grad = True
        opt_params = list(t1.parameters())
    else:
        raise ValueError(mode)

    opt = torch.optim.AdamW(opt_params, lr=5.5e-4, weight_decay=1e-4)
    p_dev = pilots.to(dev)
    buf_r, buf_c, buf_nv = [], [], []
    buf_count = 0
    mses_t1, mses_t2 = [], []
    n_upd = 0
    use_amp = (dev.type == "cuda")
    t0 = time.perf_counter()

    batch_size = 32
    aug_times = 2
    replay_batch = 16
    replay_cap = 256
    warmup_batches = 64
    steady_stride = 3

    for b_idx, start in enumerate(range(0, y_stream.shape[0], batch_size)):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        bsz = yb.shape[0]
        nv = torch.pow(10.0, -snrb / 10.0)
        hp = extract_pilot_ls(yb, p_dev)

        ema_t1.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ho = torch.zeros_like(yb)
            ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
            ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
            pm = _pilot_mask_tensor(bsz, dev)
            h_pre1 = ema_t1(ho, pm, nv).to(torch.complex64)
            h_pre2 = predict_track2_general(ema_t1, t2, yb, p_dev, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS).to(torch.complex64)
            mses_t1.append(float(complex_mse_torch(hb, h_pre1).item()))
            mses_t2.append(float(complex_mse_torch(hb, h_pre2).item()))

            _, x_hard, _, conf = qam_soft_posterior(yb, h_pre2, p_dev, nv, qam_order=4)
            if float(conf[:, DATA_SYM_INDICES, :].mean().item()) < 0.68:
                continue

            r_cur = yb / x_hard
            for k, si in enumerate(PILOT_SYM_INDICES):
                r_cur[:, si, :] = hp[:, k, :]
                conf[:, si, :] = 1.0
            innov_sq = (r_cur - h_pre2).real.square() + (r_cur - h_pre2).imag.square()
            x_pwr = x_hard.real.square() + x_hard.imag.square()
            eff_nv = nv.view(bsz, 1, 1) / torch.clamp(x_pwr, min=0.1)
            inlier = (innov_sq <= (5.0 * eff_nv + 0.08)).float()
            for si in PILOT_SYM_INDICES:
                inlier[:, si, :] = 1.0
            conf_clean = conf * inlier

        buf_r.append(r_cur.detach())
        buf_c.append(conf_clean.detach())
        buf_nv.append(nv.detach())
        buf_count += bsz
        while buf_count > replay_cap and len(buf_r) > 1:
            rem = buf_r.pop(0)
            buf_c.pop(0)
            buf_nv.pop(0)
            buf_count -= rem.shape[0]

        if b_idx >= warmup_batches and ((b_idx - warmup_batches) % steady_stride != 0):
            continue

        if buf_count > bsz:
            ar, ac, anv = torch.cat(buf_r, 0), torch.cat(buf_c, 0), torch.cat(buf_nv, 0)
            ridx = torch.randint(0, ar.shape[0], (min(replay_batch, ar.shape[0]),), device=dev)
            r_use, c_use, nv_use = torch.cat([r_cur, ar[ridx]], 0), torch.cat([conf_clean, ac[ridx]], 0), torch.cat([nv, anv[ridx]], 0)
        else:
            r_use, c_use, nv_use = r_cur, conf_clean, nv

        r_rep = r_use.repeat_interleave(aug_times, 0)
        c_rep = c_use.repeat_interleave(aug_times, 0)
        nv_rep = nv_use.repeat_interleave(aug_times, 0)
        ba = r_rep.shape[0]

        t1.train()
        aux.train()
        opt.zero_grad(set_to_none=True)

        if mode == "Auxiliary_Learning":
            m_obs = sample_mae_patch_mask(ba, dev, mask_ratio=0.5)
            m_tgt = 1.0 - m_obs
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                feat, snr_emb, h_base = encode_shared(t1, r_rep, m_obs, nv_rep, use_linear_interp=False)
                h_pred = aux(feat, snr_emb, h_base)
                diff = (r_rep - h_pred).real.square() + (r_rep - h_pred).imag.square()
                w = m_tgt * c_rep.square() * (1.0 / (nv_rep + 0.025)).view(ba, 1, 1)
                loss = torch.sum(diff * w) / torch.clamp(w.sum(), min=1e-4)
        else:
            if mode == "Unified_FixedPilot":
                sym_idx = torch.zeros((ba, 2), dtype=torch.long, device=dev)
                sym_idx[:, 0], sym_idx[:, 1] = PILOT_SYM_INDICES[0], PILOT_SYM_INDICES[1]
            else:
                sym_idx = _sample_random_two_sym_indices(ba, dev)
                sym_idx[0::aug_times, 0] = PILOT_SYM_INDICES[0]
                sym_idx[0::aug_times, 1] = PILOT_SYM_INDICES[1]
            m_obs = _sym_indices_to_mask(sym_idx)
            m_tgt = 1.0 - m_obs

            if mode in ("Direct_Learning", "Unified_Learning"):
                inj = torch.rand((ba,), device=dev) < 0.35
                syn_snr = torch.empty((ba,), device=dev).uniform_(0.0, 12.0)
                add_nv = torch.where(inj, torch.clamp(torch.pow(10.0, -syn_snr / 10.0) - nv_rep, min=0.0), torch.zeros_like(nv_rep))
            else:
                add_nv = torch.zeros_like(nv_rep)

            r_in, nv_in = r_rep, nv_rep
            if (add_nv > 0).any():
                std = torch.sqrt(add_nv / 2.0).view(ba, 1, 1)
                r_in = r_rep + torch.complex(torch.randn(r_rep.shape, device=dev) * std, torch.randn(r_rep.shape, device=dev) * std)
                nv_in = nv_rep + add_nv

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h_pred = t1(r_in, m_obs, nv_in)
                diff = (r_rep - h_pred).real.square() + (r_rep - h_pred).imag.square()
                in_c = torch.sum(c_rep * m_obs, dim=(1, 2)) / torch.clamp(m_obs.sum(dim=(1, 2)), min=1.0)
                w = m_tgt * c_rep.square() * in_c.square().view(ba, 1, 1) * (1.0 / (nv_in + 0.025)).view(ba, 1, 1)
                loss = torch.sum(diff * w) / torch.clamp(w.sum(), min=1e-4)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
        opt.step()
        n_upd += 1

        with torch.no_grad():
            for pe, pw in zip(ema_t1.parameters(), t1.parameters()):
                pe.data.mul_(0.94).add_(pw.data, alpha=0.06)

    ema_t1.eval()
    return {
        "t1_model": ema_t1,
        "batch_mses_t1": mses_t1,
        "batch_mses_t2": mses_t2,
        "n_upd": n_upd,
        "elapsed_sec": time.perf_counter() - t0,
        "trainable_params": sum(p.numel() for p in opt_params),
    }


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all, y_all, snr_all = torch.from_numpy(data["h"]), torch.from_numpy(data["y"]), data["snr_db"]
    res = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            mses.append(float(complex_mse_torch(h_all[bidx].to(dev), predict_fn(y_all[bidx].to(dev), float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/paper_e3_task_aligned")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, r2d, od = Path(args.data_dir), Path(args.r2_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    def _pred_t1(m, y, s, pilots):
        hp = extract_pilot_ls(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))

    print("=" * 98)
    print(f"[E3 TASK-ALIGNED LEARNING] Auxiliary vs Direct vs Unified + Masking Ablation (FIXED em={FIXED_EM_ITERS})")
    print("=" * 98)

    modes = [
        "Auxiliary_Learning",
        "Direct_Learning",
        "Unified_Learning",
        "Unified_FixedPilot",
        "Unified_Random2_NoSNR",
    ]
    seeds = [42, 100, 2026]
    rows = []
    curves = {}

    for sh_tag, tr_f, on_f, ev_f in [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt2_online.h5", "rt2_eval.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "umi_online.h5", "umi_eval.h5"),
    ]:
        print(f"\n>>> Scenario: {sh_tag}")
        tr = load_dataset_h5(dd / tr_f)
        st = load_dataset_h5(dd / on_f)
        ev = load_dataset_h5(dd / ev_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)

        t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
        t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
        t1_b.load_state_dict(torch.load(r2d / "checkpoints" / f"udd_v2_{sh_tag}.pt", map_location=dev, weights_only=True))
        t2_b.load_state_dict(torch.load(r2d / "checkpoints" / f"neural_em_{sh_tag}.pt", map_location=dev, weights_only=True))
        t1_b.to(dev).eval()
        t2_b.to(dev).eval()

        torch.manual_seed(0)
        aux_b = pretrain_aux_head_offline(t1_b, tr, device=args.device, epochs=25)

        y_on, h_on, s_on = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])
        curves[sh_tag] = {}

        # Frozen reference
        r_f1 = eval_grid(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev, args.device)
        r_f2 = eval_grid(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
        print(f"  {'Frozen':<24} | T1 15/20dB: {r_f1[15.0]:.5f} / {r_f1[20.0]:.5f} | T2 15/20dB: {r_f2[15.0]:.5f} / {r_f2[20.0]:.5f}")
        for trk, rdict in [("T1", r_f1), ("T2", r_f2)]:
            for snr, cmse in rdict.items():
                rows.append({"shift": sh_tag, "seed": 0, "mode": "Frozen", "estimator": trk, "snr_db": snr, "complex_mse": cmse, "trainable_params": 0, "online_auc_t1": np.nan})

        for mode in modes:
            agg_t1, agg_t2, aucs = [], [], []
            for sd in seeds:
                torch.manual_seed(sd)
                np.random.seed(sd)
                perm = torch.randperm(y_on.shape[0])
                out = run_e3_online_mode(mode, t1_b, t2_b, aux_b, y_on[perm], h_on[perm], s_on[perm], pilots, device=args.device)
                m1 = out["t1_model"]
                r1 = eval_grid(lambda y, s: _pred_t1(m1, y, s, pilots), ev, args.device)
                r2 = eval_grid(lambda y, s: predict_track2_general(m1, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
                agg_t1.append(r1)
                agg_t2.append(r2)
                auc1 = float(np.mean(out["batch_mses_t1"]))
                aucs.append(auc1)
                for trk, rdict in [("T1", r1), ("T2", r2)]:
                    for snr, cmse in rdict.items():
                        rows.append({
                            "shift": sh_tag, "seed": sd, "mode": mode, "estimator": trk,
                            "snr_db": snr, "complex_mse": cmse,
                            "trainable_params": out["trainable_params"], "online_auc_t1": auc1,
                        })
                if sd == seeds[0]:
                    curves[sh_tag][mode] = {"batch_mses_t1": out["batch_mses_t1"], "batch_mses_t2": out["batch_mses_t2"]}

            t1_05 = np.mean([d[5.0] for d in agg_t1])
            t1_15, t1_15s = np.mean([d[15.0] for d in agg_t1]), np.std([d[15.0] for d in agg_t1])
            t1_20, t1_20s = np.mean([d[20.0] for d in agg_t1]), np.std([d[20.0] for d in agg_t1])
            t2_15 = np.mean([d[15.0] for d in agg_t2])
            t2_20 = np.mean([d[20.0] for d in agg_t2])
            print(
                f"  {mode:<24} | T1 5/15/20dB: {t1_05:.5f} / {t1_15:.5f}±{t1_15s:.5f} / {t1_20:.5f}±{t1_20s:.5f} | "
                f"T2 15/20dB: {t2_15:.5f} / {t2_20:.5f} | AUC_T1={np.mean(aucs):.5f}"
            )

    pd.DataFrame(rows).to_csv(od / "e3_task_aligned_results.csv", index=False)
    with open(od / "e3_causal_curves.json", "w") as f:
        json.dump(curves, f)
    print(f"\nSaved E3 results to {od}")


if __name__ == "__main__":
    main()
