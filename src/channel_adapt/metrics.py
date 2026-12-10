"""Standardized evaluation metrics and complexity accounting for OFDM channel estimation.

All primary channel estimation MSE values are reported in TRUE COMPLEX MSE:
    MSE_complex = E[ |H - H_hat|^2 ] = E[ (Re(H)-Re(H_hat))^2 + (Im(H)-Im(H_hat))^2 ]
Since Sionna normalizes channels to E[|H|^2] = 1, MSE_complex == NMSE.

Note on ChannelMAE paper CSV parity:
    In the official ChannelMAE code (online_ttt_v3.py), neural models compute
    mse(real_stacked_H, real_stacked_H_hat) which averages over the real/imag axis,
    yielding MSE_real_stacked = 0.5 * MSE_complex, while LS/ALMMSE/LMMSE in
    baselines.py compute MSE_complex directly. We report MSE_complex everywhere
    for apples-to-apples fairness, and expose `complex_to_real_stacked_mse` solely
    for 1-to-1 verification against ChannelMAE's published CSVs.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import torch


def complex_mse_np(h_true: np.ndarray, h_pred: np.ndarray) -> float:
    """Exact complex MSE: mean(|H - H_hat|^2)."""
    diff = h_true - h_pred
    return float(np.mean(diff.real * diff.real + diff.imag * diff.imag))


def complex_mse_torch(h_true: torch.Tensor, h_pred: torch.Tensor) -> torch.Tensor:
    """Exact complex MSE for either complex tensors [..., Ns, Nf] or real-stacked [..., 2, Ns, Nf]."""
    if torch.is_complex(h_true):
        diff = h_true - h_pred
        return torch.mean(diff.real.square() + diff.imag.square())
    # Real-stacked along dim=-3 ([B, 2, Ns, Nf]) or dim=-1 ([B, Ns, Nf, 2]):
    # Mean over real/imag is 0.5 * complex MSE, so multiply by 2.0.
    return 2.0 * torch.mean((h_true - h_pred).square())


def real_stacked_mse_np(h_true: np.ndarray, h_pred: np.ndarray) -> float:
    """Half of complex MSE, matching ChannelMAE's real-stacked Keras MSE convention."""
    return 0.5 * complex_mse_np(h_true, h_pred)


def mse_gain_db(mse_baseline: float, mse_method: float) -> float:
    """Positive dB gain when method has lower MSE than baseline."""
    if mse_method <= 0.0 or mse_baseline <= 0.0:
        return 0.0
    return 10.0 * math.log10(mse_baseline / mse_method)


def complex_to_ri(x: torch.Tensor) -> torch.Tensor:
    """Convert complex tensor [B, Ns, Nf] -> float32 [B, 2, Ns, Nf]."""
    return torch.stack([x.real, x.imag], dim=1).to(torch.float32)


def ri_to_complex(x: torch.Tensor) -> torch.Tensor:
    """Convert float32 [B, 2, Ns, Nf] -> complex64 [B, Ns, Nf]."""
    return torch.complex(x[:, 0].float(), x[:, 1].float())


def qpsk_ser_torch(x_true: torch.Tensor, x_hat: torch.Tensor, data_mask: torch.Tensor | None = None) -> float:
    """Compute QPSK symbol error rate on data REs (or all REs if data_mask is None)."""
    err = (torch.sign(x_true.real) != torch.sign(x_hat.real)) | (
        torch.sign(x_true.imag) != torch.sign(x_hat.imag)
    )
    if data_mask is not None:
        m = data_mask.bool()
        if m.ndim == 2:
            m = m.unsqueeze(0).expand_as(err)
        err = err[m]
    return float(err.float().mean().item())


def summarize_online_curve(batch_mses: Sequence[float]) -> Dict[str, float]:
    """Summarize causal online adaptation curve: initial, early, mid, final, AUC, stability."""
    arr = np.asarray(batch_mses, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {}
    w = max(1, min(10, n // 5))
    return {
        "online_init_mse": float(np.mean(arr[:w])),
        "online_b20_mse": float(np.mean(arr[min(15, n - 1) : min(25, n)])),
        "online_b50_mse": float(np.mean(arr[min(45, n - 1) : min(55, n)])),
        "online_final_mse": float(np.mean(arr[-w:])),
        "online_auc_mse": float(np.mean(arr)),
        "online_tail_std": float(np.std(arr[max(0, n // 2) :])),
        "online_max_spike": float(np.max(arr)),
    }
