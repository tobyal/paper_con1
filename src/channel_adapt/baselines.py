"""Classical & Oracle Channel Estimation Baselines (strictly in complex MSE).

Includes:
- LS (bilinear interpolation of pilot LS)
- ALMMSE (oracle separable Kronecker R_f (x) R_t LMMSE using target true H)
- JointOracleLMMSE (oracle full joint 1008x144 LMMSE using target true H)
- GeniePerSampleLMMSE (matches ChannelMAE's `lmmse_baseline` per-sample rank-1 oracle)
- DDCE (hard decision-directed channel estimation baseline)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data_gen import NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES
from .symbol_recovery import qpsk_hard_recovery


def extract_pilot_ls(y: torch.Tensor, pilots: torch.Tensor) -> torch.Tensor:
    """Compute pilot LS estimate H_p = Y_p / X_p -> [B, 2, 72] complex64."""
    p_idx = list(PILOT_SYM_INDICES)
    y_p = y[:, p_idx, :]  # [B, 2, 72]
    p_b = pilots.to(y.device).unsqueeze(0)
    return (y_p / p_b).to(torch.complex64)


def ls_bilinear_estimate(y: torch.Tensor, pilots: torch.Tensor) -> torch.Tensor:
    """LS estimation at pilot positions followed by exact 2D bilinear interpolation (linear in time)."""
    h_p = extract_pilot_ls(y, pilots)  # [B, 2, 72]
    # Note: pilot symbols are at indices 3 and 10 out of 0..13 (all 72 subcarriers are pilots).
    # Match ChannelMAE / tf.image.resize(..., method="bilinear") which maps [2, 72] -> [14, 72].
    h_ri = torch.stack([h_p.real, h_p.imag], dim=1)  # [B, 2, 2, 72]
    h_up = F.interpolate(h_ri, size=(NUM_SYMBOLS, NUM_SUBCARRIERS), mode="bilinear", align_corners=False)
    return torch.complex(h_up[:, 0], h_up[:, 1]).to(torch.complex64)


def fit_oracle_separable_cov(h_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Estimate oracle population frequency (72x72) and time (14x14) covariance matrices from true H."""
    # h_true: [N, 14, 72] complex64
    h = h_true.to(torch.complex64)
    n, ns, nf = h.shape
    # R_f = E[H[t]^H ...]: [72, 72]
    h_f = h.reshape(n * ns, nf)
    r_f = (h_f.T @ h_f.conj()) / float(n * ns)
    # R_t = E[H[:, f] H[:, f]^H]: [14, 14]
    h_t = h.permute(0, 2, 1).reshape(n * nf, ns)
    r_t = (h_t.T @ h_t.conj()) / float(n * nf)
    # Symmetrize Hermitian
    r_f = 0.5 * (r_f + r_f.conj().T)
    r_t = 0.5 * (r_t + r_t.conj().T)
    return r_f, r_t


def apply_separable_lmmse(
    h_p: torch.Tensor,
    r_f: torch.Tensor,
    r_t: torch.Tensor,
    noise_var: torch.Tensor | float,
) -> torch.Tensor:
    """Exact separable (Kronecker) LMMSE interpolation from pilot LS H_p [B, 2, 72] -> [B, 14, 72].

    Applies 2D Kronecker Wiener filter with R = R_t (x) R_f (strictly optimal under separable cov,
    even tighter than Sionna sequential f-then-t ALMMSE!).
    """
    device = h_p.device
    r_f = r_f.to(device)
    r_t = r_t.to(device)
    p_idx = list(PILOT_SYM_INDICES)

    # Full Kronecker covariance R_hp_hp = R_t[p, p] (x) R_f  [144, 144]
    # and R_h_hp = R_t[:, p] (x) R_f  [1008, 144]
    r_tp = r_t[p_idx, :][:, p_idx]  # [2, 2]
    r_t_all_p = r_t[:, p_idx]       # [14, 2]
    r_pp = torch.kron(r_tp, r_f)    # [144, 144]
    r_hp = torch.kron(r_t_all_p, r_f)  # [1008, 144]

    return apply_joint_lmmse_batched(h_p, r_hp, r_pp, noise_var)


def apply_sequential_almmse(
    h_p: torch.Tensor,
    r_f: torch.Tensor,
    r_t: torch.Tensor,
    noise_var: torch.Tensor | float,
) -> torch.Tensor:
    """Matches Sionna LMMSEInterpolator(order='f-t') exactly (ALMMSE in ChannelMAE paper)."""
    device = h_p.device
    r_f = r_f.to(device)
    r_t = r_t.to(device)
    bsz = h_p.shape[0]
    p_idx = list(PILOT_SYM_INDICES)

    if isinstance(noise_var, (int, float)):
        nv = float(noise_var)
        eye_f = torch.eye(NUM_SUBCARRIERS, device=device, dtype=torch.complex64)
        w_f = torch.linalg.solve(r_f + nv * eye_f, r_f).conj().T  # R_f (R_f + nv I)^-1
        # Step 1: frequency smoothing on pilot symbols -> [B, 2, 72]
        h_pf = torch.einsum("fg,btg->btf", w_f, h_p)
        # Residual noise variance after freq smoothing: trace(R_f - W_f R_f) / Nf
        res_var = torch.real(torch.trace(r_f - w_f @ r_f)) / float(NUM_SUBCARRIERS)
        res_var = torch.clamp(res_var, min=1e-6)
        r_tp = r_t[p_idx, :][:, p_idx]
        r_t_all_p = r_t[:, p_idx]
        eye_t = torch.eye(len(p_idx), device=device, dtype=torch.complex64)
        w_t = torch.linalg.solve((r_tp + res_var * eye_t).T, r_t_all_p.T).T  # [14, 2]
        return torch.einsum("st,btf->bsf", w_t, h_pf)
    else:
        nv_vec = noise_var.reshape(-1).to(device)
        out = torch.empty((bsz, NUM_SYMBOLS, NUM_SUBCARRIERS), device=device, dtype=torch.complex64)
        for i in range(bsz):
            out[i : i + 1] = apply_sequential_almmse(h_p[i : i + 1], r_f, r_t, float(nv_vec[i].item()))
        return out


def fit_oracle_joint_cov(h_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit full non-separable oracle cross-covariance R_{H, H_p} [1008, 144] and R_{H_p, H_p} [144, 144]."""
    h = h_true.to(torch.complex64)
    n = h.shape[0]
    p_idx = list(PILOT_SYM_INDICES)
    h_flat = h.reshape(n, -1)                  # [N, 1008]
    hp_flat = h[:, p_idx, :].reshape(n, -1)    # [N, 144]
    r_hp = (h_flat.T @ hp_flat.conj()) / float(n)
    r_pp = (hp_flat.T @ hp_flat.conj()) / float(n)
    r_pp = 0.5 * (r_pp + r_pp.conj().T)
    return r_hp, r_pp


def apply_joint_lmmse_batched(
    h_p: torch.Tensor,
    r_hp: torch.Tensor,
    r_pp: torch.Tensor,
    noise_var: torch.Tensor | float,
) -> torch.Tensor:
    """Compute H_hat = R_{H, H_p} (R_{H_p, H_p} + sigma2 I)^{-1} H_p efficiently on GPU."""
    device = h_p.device
    r_hp = r_hp.to(device=device, dtype=torch.complex64)
    r_pp = r_pp.to(device=device, dtype=torch.complex64)
    bsz = h_p.shape[0]
    hp_flat = h_p.reshape(bsz, -1)  # [B, 144]
    d_p = hp_flat.shape[1]
    eye_p = torch.eye(d_p, device=device, dtype=torch.complex64)

    if isinstance(noise_var, (int, float)):
        nv = float(noise_var)
        # Solve (R_pp + nv I) X = H_p^T -> [144, B]
        a = r_pp + (nv + 1e-6) * eye_p
        sol = torch.linalg.solve(a, hp_flat.T)  # [144, B]
        h_hat = (r_hp @ sol).T.reshape(bsz, NUM_SYMBOLS, NUM_SUBCARRIERS)
        return h_hat

    # Per-sample noise_var [B]: group by unique values if few, else batched solve
    nv_vec = noise_var.reshape(bsz).to(device=device, dtype=torch.float32)
    # Eigendecompose R_pp once: R_pp = U diag(lam) U^H -> O(B * 144^2) without batched LU!
    evals, evecs = torch.linalg.eigh(r_pp)
    evals = torch.clamp(evals.real, min=0.0)  # [144]
    # proj = U^H H_p^T -> [B, 144]
    proj = hp_flat @ evecs.conj()  # wait: (U^H h)^T = h^T U^* -> check: (U^H h)_k = sum_j U^*_{jk} h_j = (h @ U.conj())_k!
    # Divide by (lam_k + nv_b)
    denom = evals.unsqueeze(0) + nv_vec.unsqueeze(1) + 1e-6  # [B, 144]
    scaled = proj / denom.to(torch.complex64)
    # sol = U @ scaled^T -> [B, 144] = scaled @ U^T
    sol = scaled @ evecs.T
    h_hat = (sol @ r_hp.T).reshape(bsz, NUM_SYMBOLS, NUM_SUBCARRIERS)
    return h_hat


def genie_persample_lmmse(
    h_true: torch.Tensor,
    h_p_noisy: torch.Tensor,
    noise_var: float,
) -> torch.Tensor:
    """Matches ChannelMAE's `lmmse_baseline`: per-sample rank-1 oracle at pilots + bilinear time interp."""
    device = h_p_noisy.device
    p_idx = list(PILOT_SYM_INDICES)
    hp_true = h_true[:, p_idx, :].to(device=device, dtype=torch.complex64)  # [B, 2, 72]
    hp_noisy = h_p_noisy.to(device=device, dtype=torch.complex64)
    # For rank-1 R = h h^H: h h^H (h h^H + nv I)^-1 y = (h^H y / (||h||^2 + nv)) * h!
    # Exact Woodbury identity (1000x faster than 72x72 pinv loop!)
    norm_sq = torch.sum(hp_true.real.square() + hp_true.imag.square(), dim=-1, keepdim=True)  # [B, 2, 1]
    inner = torch.sum(torch.conj(hp_true) * hp_noisy, dim=-1, keepdim=True)                   # [B, 2, 1]
    h_mmse_p = (inner / (norm_sq + float(noise_var))) * hp_true                               # [B, 2, 72]

    h_ri = torch.stack([h_mmse_p.real, h_mmse_p.imag], dim=1)  # [B, 2, 2, 72]
    h_up = F.interpolate(h_ri, size=(NUM_SYMBOLS, NUM_SUBCARRIERS), mode="bilinear", align_corners=False)
    return torch.complex(h_up[:, 0], h_up[:, 1]).to(torch.complex64)


def ddce_baseline(
    y: torch.Tensor,
    pilots: torch.Tensor,
    noise_var: float,
    num_iters: int = 3,
) -> torch.Tensor:
    """Standard hard Decision-Directed Channel Estimation (DDCE) baseline."""
    h_cur = ls_bilinear_estimate(y, pilots)
    for _ in range(num_iters):
        x_hat, _ = qpsk_hard_recovery(y, h_cur, pilots, noise_var)
        h_cur = y / x_hat
    return h_cur
