"""Final Supplementary Experiment F2: Strict De-Confounded Task-Aligned Ablation.

Eliminates ALL confounders from E3 (input type, mask interpolation, SNR noise injection,
loss weighting, supervision source, and update budget) so the ONLY variable across groups
is the online learning path:

  1. Aux_MaskSSL     : Independent pretrained 2-block aux head reconstructing RANDOM 2-symbol
                       masked channels WITH THE EXACT SAME exact_two_symbol_linear_interp,
                       0-12 dB SNR noise injection, SNR/confidence loss weights, and update
                       budget; updates shared_encoder + aux_head (main_head FROZEN).
  2. Aux_SameInput   : Strictest branch-decoupling control — independent pretrained 2-block aux
                       head receiving the EXACT SAME [3, 10] pilot input + linear interp +
                       0-12 dB SNR noise injection + loss weights; updates shared_encoder +
                       aux_head (main_head FROZEN).
  3. Direct_Learning : Direct [3, 10] channel reconstruction through main_head, updating ONLY
                       the EXACT SAME shared_encoder (main_head FROZEN).
  4. Unified_Learning: Direct [3, 10] channel reconstruction through main_head, updating the
                       ENTIRE UnifiedDDNetV2 (shared_encoder + main_head).

Evaluated over 3 TRULY INDEPENDENT REPEATS (3 independent offline initializations x 3
independent online streams x 3 training seeds) on strictly unseen final test sets
(`umi_f3_final_test.h5` and `rt2_f3_final_test.h5`), reporting BOTH T1 and frozen T2 (em=2).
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
import torch.nn as nn
import torch.nn.functional as F

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import predict_track2_general
from channel_adapt.metrics import complex_mse_torch, complex_to_ri, ri_to_complex
from channel_adapt.online_trainers import _pilot_mask_tensor, _sample_random_two_sym_indices, _sym_indices_to_mask
from channel_adapt.qam_and_simo import qam_soft_posterior
from channel_adapt.round2_models import FiLM2DDelayDopplerBlock, FullFrameNeuralEMNet, UnifiedDDNetV2, exact_two_symbol_linear_interp

FIXED_EM_ITERS = 2


class MatchedAuxDecoderHead(nn.Module):
    """Exact same architecture & capacity as UnifiedDDNetV2's main head (2 FiLM2D blocks + norm + conv)."""

    def __init__(self, channels: int = 36, snr_dim: int = 36):
        super().__init__()
        self.blocks = nn.ModuleList([FiLM2DDelayDopplerBlock(channels, snr_dim) for _ in range(2)])
        self.head_norm = nn.GroupNorm(4, channels)
        self.head = nn.Conv2d(channels, 2, kernel_size=(3, 3), padding=(1, 1))

    def forward(self, feat: torch.Tensor, snr_emb: torch.Tensor, h_interp: torch.Tensor) -> torch.Tensor:
        x = feat
        for blk in self.blocks:
            x = blk(x, snr_emb)
        delta = self.head(F.gelu(self.head_norm(x)))
        return h_interp + ri_to_complex(delta)


def encode_shared_strict(model: UnifiedDDNetV2, h_obs_complex: torch.Tensor, mask: torch.Tensor, noise_var: torch.Tensor):
    """EXACT same shared encoder forward (stem + snr_mlp + blocks[0..2]) with exact_two_symbol_linear_interp."""
    bsz = h_obs_complex.shape[0]
    device = h_obs_complex.device
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0).expand(bsz, -1, -1)
    h_masked = h_obs_complex * m.to(torch.complex64)
    h_interp = exact_two_symbol_linear_interp(h_masked, m)
    mag_interp = torch.sqrt(h_interp.real.square() + h_interp.imag.square() + 1e-6).unsqueeze(1)
    nv = noise_var.reshape(bsz, 1).to(device=device, dtype=torch.float32)
    snr_emb = model.snr_mlp(torch.log10(torch.clamp(nv, min=1e-4, max=10.0)))
    coord = model.sym_coord.expand(bsz, -1, -1, -1)
    x = torch.cat([complex_to_ri(h_masked), complex_to_ri(h_interp), mag_interp, m.unsqueeze(1), coord], dim=1)
    feat = model.stem(x)
    for i in range(3):
        feat = model.blocks[i](feat, snr_emb)
    return feat, snr_emb, h_interp


def shared_encoder_params(model: UnifiedDDNetV2) -> List[nn.Parameter]:
    params = list(model.stem.parameters()) + list(model.snr_mlp.parameters())
    for i in range(3):
        params += list(model.blocks[i].parameters())
    return params


def pretrain_matched_aux_head(
    t1_base: UnifiedDDNetV2,
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    aux_kind: str,
    device: str = "cuda",
    epochs: int = 35,
    batch_size: int = 128,
) -> MatchedAuxDecoderHead:
    """Pretrain independent aux head offline with shared_encoder FROZEN so t=0 init is 100% identical!

    Uses the EXACT SAME SNR-balanced loss, 0-12 dB noise injection, and exact_two_symbol_linear_interp
    as UnifiedDDNetV2 offline pretraining!
    """
    dev = torch.device(device)
    t1_f = copy.deepcopy(t1_base).to(dev).eval()
    for p in t1_f.parameters():
        p.requires_grad = False
    aux = MatchedAuxDecoderHead(channels=36, snr_dim=36).to(dev)
    opt = torch.optim.AdamW(aux.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    h_tr, y_tr, x_tr, s_tr = torch.from_numpy(tr_data["h"]).to(dev), torch.from_numpy(tr_data["y"]).to(dev), torch.from_numpy(tr_data["x"]).to(dev), torch.from_numpy(tr_data["snr_db"]).to(dev)
    h_va, y_va, x_va, s_va = torch.from_numpy(va_data["h"]).to(dev), torch.from_numpy(va_data["y"]).to(dev), torch.from_numpy(va_data["x"]).to(dev), torch.from_numpy(va_data["snr_db"]).to(dev)
    best_v, best_st = 1e9, None

    for ep in range(epochs):
        aux.train()
        perm = torch.randperm(h_tr.shape[0], device=dev)
        for st in range(0, h_tr.shape[0], batch_size):
            idx = perm[st : st + batch_size]
            hb, yb, xb, sb = h_tr[idx], y_tr[idx], x_tr[idx], s_tr[idx]
            bsz = hb.shape[0]
            r_full = yb / xb
            nv = torch.pow(10.0, -sb / 10.0)
            inj = torch.rand((bsz,), device=dev) < 0.5
            tgt_s = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
            add_nv = torch.where(inj, torch.clamp(torch.pow(10.0, -tgt_s / 10.0) - nv, min=0.0), torch.zeros_like(nv))
            if (add_nv > 0).any():
                std = torch.sqrt(add_nv / 2.0).view(bsz, 1, 1)
                r_full = r_full + torch.complex(torch.randn(r_full.shape, device=dev) * std, torch.randn(r_full.shape, device=dev) * std)
                nv = nv + add_nv

            if aux_kind == "same_input":
                mask = _pilot_mask_tensor(bsz, dev)
            else:
                # Random 2-symbol masked SSL (different symbol pairs, SAME linear interp!)
                sym_idx = _sample_random_two_sym_indices(bsz, dev)
                mask = _sym_indices_to_mask(sym_idx)

            with torch.no_grad():
                feat, snr_emb, h_interp = encode_shared_strict(t1_f, r_full, mask, nv)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = aux(feat, snr_emb, h_interp)
                d = (hb - pred).real.square() + (hb - pred).imag.square()
                w = (1.0 / (nv + 0.04)).view(bsz, 1, 1)
                loss = torch.mean(d * w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aux.parameters(), 2.0)
            opt.step()
        sch.step()

        aux.eval()
        with torch.no_grad():
            vms = []
            for st in range(0, h_va.shape[0], 256):
                hb, yb, xb, sb = h_va[st:st+256], y_va[st:st+256], x_va[st:st+256], s_va[st:st+256]
                nv = torch.pow(10.0, -sb / 10.0)
                r_f = yb / xb
                m_v = _pilot_mask_tensor(hb.shape[0], dev) if aux_kind == "same_input" else _sym_indices_to_mask(_sample_random_two_sym_indices(hb.shape[0], dev))
                fv, sv, iv = encode_shared_strict(t1_f, r_f, m_v, nv)
                pv = aux(fv, sv, iv)
                vms.append(float(complex_mse_torch(hb, pv).item()))
            vm = float(np.mean(vms))
        if vm < best_v:
            best_v, best_st = vm, copy.deepcopy(aux.state_dict())
    aux.load_state_dict(best_st)
    aux.eval()
    return aux, best_v


def run_f2_strict_online(
    mode: str,
    t1_base: UnifiedDDNetV2,
    t2_base: FullFrameNeuralEMNet,
    aux_base: MatchedAuxDecoderHead | None,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    device: str = "cuda",
) -> Dict:
    """Zero-confounder F2 online training: IDENTICAL interp, SNR noise inj, supervision, weights, budget!"""
    dev = torch.device(device)
    t1 = copy.deepcopy(t1_base).to(dev)
    t2 = copy.deepcopy(t2_base).to(dev).eval()
    ema_t1 = copy.deepcopy(t1).to(dev).eval()
    aux = copy.deepcopy(aux_base).to(dev) if aux_base is not None else None
    for p in list(t2.parameters()) + list(ema_t1.parameters()):
        p.requires_grad = False

    if mode in ("Aux_MaskSSL", "Aux_SameInput"):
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
    elif mode == "Unified_Learning":
        for p in t1.parameters():
            p.requires_grad = True
        opt_params = list(t1.parameters())
    else:
        raise ValueError(mode)

    opt = torch.optim.AdamW(opt_params, lr=5.5e-4, weight_decay=1e-4)
    p_dev = pilots.to(dev)
    buf_r, buf_h2, buf_c, buf_nv = [], [], [], []
    buf_count = 0
    mses_t1, mses_t2 = [], []
    n_upd = 0
    use_amp = (dev.type == "cuda")
    t0 = time.perf_counter()

    for b_idx, start in enumerate(range(0, y_stream.shape[0], 32)):
        yb = y_stream[start : start + 32].to(dev)
        hb = h_stream[start : start + 32].to(dev)
        snrb = snr_stream[start : start + 32].to(dev)
        bsz = yb.shape[0]
        nv = torch.pow(10.0, -snrb / 10.0)
        hp = extract_pilot_ls(yb, p_dev)

        ema_t1.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ho = torch.zeros_like(yb)
            ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            pm = _pilot_mask_tensor(bsz, dev)
            h_pre1 = ema_t1(ho, pm, nv).to(torch.complex64)
            h_pre2 = predict_track2_general(ema_t1, t2, yb, p_dev, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS).to(torch.complex64)
            mses_t1.append(float(complex_mse_torch(hb, h_pre1).item()))
            mses_t2.append(float(complex_mse_torch(hb, h_pre2).item()))

            _, x_hard, _, conf = qam_soft_posterior(yb, h_pre2, p_dev, nv, qam_order=4)
            r_cur = yb / x_hard
            r_cur[:, 3, :], r_cur[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            conf[:, 3, :], conf[:, 10, :] = 1.0, 1.0
            innov = (r_cur - h_pre2).real.square() + (r_cur - h_pre2).imag.square()
            eff_nv = nv.view(bsz, 1, 1) / torch.clamp(x_hard.real.square() + x_hard.imag.square(), min=0.1)
            inl = (innov <= (5.0 * eff_nv + 0.08)).float()
            inl[:, 3, :], inl[:, 10, :] = 1.0, 1.0
            c_clean = conf * inl

        buf_r.append(r_cur.detach()); buf_h2.append(h_pre2.detach()); buf_c.append(c_clean.detach()); buf_nv.append(nv.detach())
        buf_count += bsz
        while buf_count > 256 and len(buf_r) > 1:
            buf_count -= buf_r.pop(0).shape[0]; buf_h2.pop(0); buf_c.pop(0); buf_nv.pop(0)

        if b_idx >= 64 and ((b_idx - 64) % 3 != 0):
            continue

        if buf_count > bsz:
            ar, ah2, ac, anv = torch.cat(buf_r, 0), torch.cat(buf_h2, 0), torch.cat(buf_c, 0), torch.cat(buf_nv, 0)
            ri = torch.randint(0, ar.shape[0], (min(16, ar.shape[0]),), device=dev)
            r_u, h2_u, c_u, nv_u = torch.cat([r_cur, ar[ri]], 0), torch.cat([h_pre2, ah2[ri]], 0), torch.cat([c_clean, ac[ri]], 0), torch.cat([nv, anv[ri]], 0)
        else:
            r_u, h2_u, c_u, nv_u = r_cur, h_pre2, c_clean, nv

        # IDENTICAL 2-view construction (clean + 0-12 dB SNR noise injection) for ALL 4 modes!
        bu = r_u.shape[0]
        r_rep = torch.cat([r_u, r_u], 0)
        h2_rep = torch.cat([h2_u, h2_u], 0)
        c_rep = torch.cat([c_u, c_u], 0)
        nv_rep = torch.cat([nv_u, nv_u], 0)
        ba = r_rep.shape[0]

        if mode == "Aux_MaskSSL":
            sym_idx = _sample_random_two_sym_indices(ba, dev)
            m_obs = _sym_indices_to_mask(sym_idx)
        else:
            # Aux_SameInput, Direct_Learning, AND Unified_Learning ALL use exact [3, 10] pilot mask!
            m_obs = _pilot_mask_tensor(ba, dev)
        m_tgt = 1.0 - m_obs

        syn_snr = torch.empty((bu,), device=dev).uniform_(0.0, 12.0)
        add_nv = torch.cat([torch.zeros_like(nv_u), torch.clamp(torch.pow(10.0, -syn_snr / 10.0) - nv_u, min=0.0)], 0)
        std = torch.sqrt(add_nv / 2.0).view(ba, 1, 1)
        r_in = r_rep + torch.complex(torch.randn(r_rep.shape, device=dev) * std, torch.randn(r_rep.shape, device=dev) * std)
        nv_in = nv_rep + add_nv

        t1.train()
        if aux is not None:
            aux.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if mode in ("Aux_MaskSSL", "Aux_SameInput"):
                feat, snr_emb, h_interp = encode_shared_strict(t1, r_in, m_obs, nv_in)
                h_pred = aux(feat, snr_emb, h_interp)
            else:
                h_pred = t1(r_in, m_obs, nv_in)

            # IDENTICAL hybrid supervision loss & SNR/confidence weighting across ALL 4 modes!
            diff1 = (r_rep - h_pred).real.square() + (r_rep - h_pred).imag.square()
            diff_ref = (h2_rep - h_pred).real.square() + (h2_rep - h_pred).imag.square()
            in_c = torch.sum(c_rep * m_obs, dim=(1, 2)) / torch.clamp(m_obs.sum(dim=(1, 2)), min=1.0)
            snrw = (1.0 / (nv_in + 0.04)).view(ba, 1, 1)
            tau2 = 0.18 * 0.18
            alpha_b = (nv_rep.square() / (nv_rep.square() + tau2)).view(ba, 1, 1)
            w_obs = m_tgt * (1.0 - alpha_b) * c_rep.square() * in_c.square().view(ba, 1, 1) * snrw
            w_ref = m_tgt * alpha_b * in_c.square().view(ba, 1, 1) * snrw
            loss = (torch.sum(diff1 * w_obs) + torch.sum(diff_ref * w_ref)) / torch.clamp(w_obs.sum() + w_ref.sum(), min=1e-4)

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


def load_h5(p: Path) -> Dict[str, np.ndarray]:
    with h5py.File(p, "r") as hf:
        return {k: hf[k][:] for k in hf.keys()}


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all, y_all, snr_all = torch.from_numpy(data["h"]), torch.from_numpy(data["y"]), data["snr_db"]
    res = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            b = idx[s : s + batch_size]
            mses.append(float(complex_mse_torch(h_all[b].to(dev), predict_fn(y_all[b].to(dev), float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--out-dir", type=str, default="runs/final_f2_task_aligned")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, cd, od = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    def _pred_t1(m, y, s, pilots):
        hp = extract_pilot_ls(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))

    print("=" * 98)
    print("[F2 STRICT TASK-ALIGNED ABLATION] Zero Confounders | 3 Truly Independent Repeats")
    print("=" * 98)

    modes = ["Aux_MaskSSL", "Aux_SameInput", "Direct_Learning", "Unified_Learning"]
    rows = []
    curves = {}

    for base_name, tr_f, va_f, on_tmpl, test_f in [
        ("uma_to_umi", "uma_offline_train.h5", "uma_offline_eval.h5", "umi_f3_online_rep{}.h5", "umi_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_offline_eval.h5", "rt2_f3_online_rep{}.h5", "rt2_f3_final_test.h5"),
    ]:
        print(f"\n>>> Scenario: {base_name}")
        tr = load_dataset_h5(dd / tr_f)
        va = load_dataset_h5(dd / va_f)
        ev = load_h5(dd / test_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)
        curves[base_name] = {}

        agg = {m: {"T1": [], "T2": [], "auc": []} for m in ["Frozen"] + modes}

        for rep in range(3):
            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36).to(dev)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32).to(dev)
            t1_b.load_state_dict(torch.load(cd / f"udd_v2_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(cd / f"neural_em_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t1_b.eval(); t2_b.eval()

            # Pretrain BOTH matched auxiliary heads offline on frozen shared encoder (cached per init!)
            torch.manual_seed(500 + rep)
            aux_mask, vm_m = pretrain_matched_aux_head(t1_b, tr, va, "mask_ssl", device=args.device, epochs=35)
            torch.manual_seed(600 + rep)
            aux_same, vm_s = pretrain_matched_aux_head(t1_b, tr, va, "same_input", device=args.device, epochs=35)
            if rep == 0:
                print(f"    Matched AuxHead offline val MSE -> Aux_MaskSSL={vm_m:.5f} | Aux_SameInput={vm_s:.5f}")

            st = load_h5(dd / on_tmpl.format(rep))
            yo, ho, so = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])

            # Frozen
            r1_f = eval_grid(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev, args.device)
            r2_f = eval_grid(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
            agg["Frozen"]["T1"].append(r1_f); agg["Frozen"]["T2"].append(r2_f)
            for trk, rdict in [("T1", r1_f), ("T2", r2_f)]:
                for snr, v in rdict.items():
                    rows.append({"shift": base_name, "rep": rep, "mode": "Frozen", "estimator": trk, "snr_db": snr, "complex_mse": v, "trainable_params": 0, "online_auc_t1": np.nan})

            for mode in modes:
                torch.manual_seed(2000 + rep * 41)
                np.random.seed(2000 + rep * 41)
                ab = aux_mask if mode == "Aux_MaskSSL" else (aux_same if mode == "Aux_SameInput" else None)
                out = run_f2_strict_online(mode, t1_b, t2_b, ab, yo, ho, so, pilots, device=args.device)
                m1 = out["t1_model"]
                r1 = eval_grid(lambda y, s: _pred_t1(m1, y, s, pilots), ev, args.device)
                r2 = eval_grid(lambda y, s: predict_track2_general(m1, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
                auc1 = float(np.mean(out["batch_mses_t1"]))
                agg[mode]["T1"].append(r1); agg[mode]["T2"].append(r2); agg[mode]["auc"].append(auc1)
                for trk, rdict in [("T1", r1), ("T2", r2)]:
                    for snr, v in rdict.items():
                        rows.append({"shift": base_name, "rep": rep, "mode": mode, "estimator": trk, "snr_db": snr, "complex_mse": v, "trainable_params": out["trainable_params"], "online_auc_t1": auc1})
                if rep == 0:
                    curves[base_name][mode] = {"batch_mses_t1": out["batch_mses_t1"], "batch_mses_t2": out["batch_mses_t2"]}

        for md in ["Frozen"] + modes:
            t1l, t2l = agg[md]["T1"], agg[md]["T2"]
            s05 = f"{np.mean([d[5.0] for d in t1l]):.5f}"
            s10 = f"{np.mean([d[10.0] for d in t1l]):.5f}"
            s15 = f"{np.mean([d[15.0] for d in t1l]):.5f}±{np.std([d[15.0] for d in t1l]):.5f}"
            s20 = f"{np.mean([d[20.0] for d in t1l]):.5f}±{np.std([d[20.0] for d in t1l]):.5f}"
            t2_20 = f"{np.mean([d[20.0] for d in t2l]):.5f}"
            aucs = f" | AUC1={np.mean(agg[md]['auc']):.5f}" if md != "Frozen" else ""
            print(f"  {md:<18} | T1 5/10/15/20dB: {s05} / {s10} / {s15} / {s20} | T2 20dB:{t2_20}{aucs}")

    pd.DataFrame(rows).to_csv(od / "f2_strict_results.csv", index=False)
    with open(od / "f2_causal_curves.json", "w") as f:
        json.dump(curves, f)
    print(f"\nSaved F2 strict results to {od}")


if __name__ == "__main__":
    main()
