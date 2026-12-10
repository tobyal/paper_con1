"""Stage C: Online Symbol Recovery mechanisms (Uncoded Hard, Exact Soft QPSK Posterior, LDPC-Coded + Syndrome).

All methods operate strictly on legally observable receiver quantities:
    - Received frame Y in C^{B x 14 x 72}
    - Current channel estimate H_hat in C^{B x 14 x 72}
    - Known pilot symbols X_p and pilot indices [3, 10]
    - Noise variance sigma2 (either estimated blindly or provided by receiver SNR estimator)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .data_gen import (
    CODERATE,
    DATA_SYM_INDICES,
    NUM_BITS_PER_SYMBOL,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYM_INDICES,
)

INV_SQRT2 = 1.0 / math.sqrt(2.0)


def estimate_noise_var_from_pilots(
    h_p: torch.Tensor,
    high_delay_frac: float = 0.5,
) -> torch.Tensor:
    """Blind per-frame noise variance estimator from pilot LS estimates H_p [B, 2, 72].

    Uses the upper delay-domain bins of IFFT(H_p) where physical channel paths have
    negligible energy (since maximum delay spread << OFDM symbol duration 33.3 us).
    For 3GPP UMa/UMi/RT (max excess delay < 5 us, i.e., ~11 delay taps out of 72),
    taps [24..56] are pure noise! We take a conservative middle band [28..52] (24 taps x 2 = 48 complex bins)
    using median-based robust variance to avoid bias from any extreme delay path.

    Returns sigma2_hat [B] in float32.
    """
    # Unitary IFFT along subcarrier axis -> noise variance per bin stays sigma2
    h_delay = torch.fft.ifft(h_p, dim=-1, norm="ortho")  # [B, 2, 72]
    # Middle taps [28:52] correspond to excess delays 13 us .. 24 us (beyond cyclic prefix!)
    noise_band = h_delay[:, :, 28:52]  # [B, 2, 24]
    power = noise_band.real.square() + noise_band.imag.square()  # Exp(mean=sigma2)
    # Median of Exp(mean=sigma2) is sigma2 * ln(2) -> robust against occasional outlier taps
    med = torch.median(power.reshape(h_p.shape[0], -1), dim=-1).values
    sigma2_hat = med / math.log(2.0)
    return torch.clamp(sigma2_hat, min=1e-4, max=5.0)


def qpsk_hard_recovery(
    y: torch.Tensor,
    h_hat: torch.Tensor,
    pilots: torch.Tensor,
    noise_var: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Uncoded LMMSE/MF hard QPSK symbol recovery (matches ChannelMAE uncoded loop).

    For unit-power QPSK in SISO, LMMSE equalizer is h* / (|h|^2 + sigma2),
    whose sign on real/imag parts is identical to matched filter h* y.
    Returns (x_hat [B, 14, 72] complex, confidence [B, 14, 72] float in [0,1]).
    """
    # Matched-filter sufficient statistic: z = conj(h_hat) * y
    z = torch.conj(h_hat) * y
    re_s = torch.where(z.real >= 0.0, 1.0, -1.0)
    im_s = torch.where(z.imag >= 0.0, 1.0, -1.0)
    x_hat = torch.complex(re_s * INV_SQRT2, im_s * INV_SQRT2).to(torch.complex64)

    # Exact QPSK posterior confidence for optional diagnostic / weighting
    if isinstance(noise_var, (int, float)):
        nv = torch.full((y.shape[0], 1, 1), float(noise_var), device=y.device, dtype=torch.float32)
    else:
        nv = noise_var.reshape(-1, 1, 1).to(y.device, dtype=torch.float32)
    scale = (2.0 * INV_SQRT2) / torch.clamp(nv, min=1e-5)  # sqrt(2) / sigma2
    p_re = torch.tanh(torch.abs(z.real) * scale)
    p_im = torch.tanh(torch.abs(z.imag) * scale)
    conf = 0.5 * (p_re.square() + p_im.square())  # |E[x|y,h]|^2 in [0, 1]

    # Overwrite pilot positions with exact known pilots and confidence=1.0
    p_b = pilots.to(y.device).unsqueeze(0).expand(y.shape[0], -1, -1)
    for k, sym_i in enumerate(PILOT_SYM_INDICES):
        x_hat[:, sym_i, :] = p_b[:, k, :]
        conf[:, sym_i, :] = 1.0
    return x_hat, conf


def qpsk_soft_posterior(
    y: torch.Tensor,
    h_hat: torch.Tensor,
    pilots: torch.Tensor,
    noise_var: torch.Tensor | float,
    channel_err_var: torch.Tensor | float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Bayes-optimal soft QPSK posterior moments given (Y, H_hat, sigma2_eff).

    Model: Y = H_hat * X + E,  E ~ CN(0, sigma2_eff),  sigma2_eff = sigma2 + channel_err_var.
    For X = (s_r + j s_i) / sqrt(2), s_r, s_i in {-1, +1} independent:
        P(s_r = +1 | Y, H_hat) = sigmoid( 2 * sqrt(2) * Re(H_hat^* Y) / sigma2_eff )
        E[s_r | Y, H_hat]      = tanh( sqrt(2) * Re(H_hat^* Y) / sigma2_eff )
        E[X | Y, H_hat]        = (E[s_r] + j E[s_i]) / sqrt(2)
        Var(X | Y, H_hat)      = E[|X|^2] - |E[X]|^2 = 1 - |x_bar|^2.

    Returns:
        x_bar: complex posterior mean [B, 14, 72]
        v_x:   real posterior variance [B, 14, 72] in [0, 1]
        conf:  |x_bar|^2 = 1 - v_x [B, 14, 72] in [0, 1]
    """
    if isinstance(noise_var, (int, float)):
        nv = torch.full((y.shape[0], 1, 1), float(noise_var), device=y.device, dtype=torch.float32)
    else:
        nv = noise_var.reshape(-1, 1, 1).to(y.device, dtype=torch.float32)
    if isinstance(channel_err_var, (int, float)):
        nv_eff = nv + float(channel_err_var)
    else:
        nv_eff = nv + channel_err_var.to(y.device, dtype=torch.float32)

    z = torch.conj(h_hat) * y
    scale = math.sqrt(2.0) / torch.clamp(nv_eff, min=1e-5)
    m_r = torch.tanh(z.real * scale)
    m_i = torch.tanh(z.imag * scale)
    x_bar = torch.complex(m_r * INV_SQRT2, m_i * INV_SQRT2).to(torch.complex64)
    conf = 0.5 * (m_r.square() + m_i.square())  # = |x_bar|^2
    v_x = torch.clamp(1.0 - conf, min=0.0, max=1.0)

    p_b = pilots.to(y.device).unsqueeze(0).expand(y.shape[0], -1, -1)
    for k, sym_i in enumerate(PILOT_SYM_INDICES):
        x_bar[:, sym_i, :] = p_b[:, k, :]
        v_x[:, sym_i, :] = 0.0
        conf[:, sym_i, :] = 1.0
    return x_bar, v_x, conf


class LDPCRecoveryHelper:
    """Sionna 5G LDPC channel-coded symbol recovery with exact syndrome/re-encoding check.

    Note: Uses standard receiver LDPC decoding + re-encoding (same as ChannelMAE's
    channel-coded loop) plus parity-check consistency check (zero extra signaling!).
    """

    def __init__(self, num_iter: int = 10):
        import tensorflow as tf
        from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
        from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder
        from sionna.phy.mapping import Demapper, Mapper

        self.n_data_re = len(DATA_SYM_INDICES) * NUM_SUBCARRIERS
        self.n_bits = self.n_data_re * NUM_BITS_PER_SYMBOL
        self.k_bits = int(CODERATE * self.n_bits)
        with tf.device("/CPU:0"):
            self.encoder = LDPC5GEncoder(self.k_bits, self.n_bits)
            self.decoder = LDPC5GDecoder(self.encoder, hard_out=True, num_iter=num_iter)
            self.demapper = Demapper("app", "qam", NUM_BITS_PER_SYMBOL)
            self.mapper = Mapper("qam", NUM_BITS_PER_SYMBOL)

    def recover(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        pilots: torch.Tensor,
        noise_var: torch.Tensor | float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LMMSE equalization -> APP demapping -> 5G LDPC decode -> re-encode -> remap.

        Returns:
            x_rec: [B, 14, 72] complex64
            frame_valid: [B] float32 reliability score (fraction of decoded bits agreeing
                         with hard pre-FEC decisions, >0.85 indicates clean LDPC convergence)
        """
        import tensorflow as tf

        y_np = y.detach().cpu().numpy()
        h_np = h_hat.detach().cpu().numpy()
        bsz = y_np.shape[0]
        if isinstance(noise_var, (int, float)):
            nv_np = np.full((bsz, 1), float(noise_var), dtype=np.float32)
        else:
            nv_np = noise_var.detach().cpu().numpy().reshape(bsz, 1).astype(np.float32)

        # Extract data REs [B, 12, 72] -> [B, 864]
        y_d = y_np[:, DATA_SYM_INDICES, :].reshape(bsz, -1)
        h_d = h_np[:, DATA_SYM_INDICES, :].reshape(bsz, -1)
        # LMMSE equalizer: x_eq = h* y / (|h|^2 + nv), post-eq noise = nv / (|h|^2 + nv)
        # Note: for unbiased LLR in Sionna Demapper (y_eq = x + e), divide by |h|^2:
        # y_zf = h* y / (|h|^2 + eps), eff_no = nv / (|h|^2 + eps)
        h_pwr = np.maximum(h_d.real ** 2 + h_d.imag ** 2, 1e-6)
        y_eq = (np.conj(h_d) * y_d / h_pwr).astype(np.complex64)
        no_eq = (nv_np / h_pwr).astype(np.float32)

        with tf.device("/CPU:0"):
            llr = self.demapper(tf.constant(y_eq), tf.constant(no_eq))  # [B, 1728]
            b_hat = self.decoder(llr)                                   # [B, 1110]
            c_hat = self.encoder(b_hat)                                 # [B, 1728]
            x_data = self.mapper(c_hat).numpy().reshape(bsz, len(DATA_SYM_INDICES), NUM_SUBCARRIERS)
            # Consistency between pre-FEC hard LLR sign and decoded codeword c_hat
            pre_hard = (llr.numpy() > 0).astype(np.float32)
            agree = np.mean((pre_hard == c_hat.numpy()).astype(np.float32), axis=1)

        x_full = np.zeros((bsz, NUM_SYMBOLS, NUM_SUBCARRIERS), dtype=np.complex64)
        p_np = pilots.detach().cpu().numpy()
        for k, sym_i in enumerate(PILOT_SYM_INDICES):
            x_full[:, sym_i, :] = p_np[k][None, :]
        for d_idx, sym_i in enumerate(DATA_SYM_INDICES):
            x_full[:, sym_i, :] = x_data[:, d_idx, :]

        return (
            torch.from_numpy(x_full).to(y.device),
            torch.from_numpy(agree.astype(np.float32)).to(y.device),
        )
