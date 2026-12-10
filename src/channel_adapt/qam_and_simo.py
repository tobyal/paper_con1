"""General Square-QAM (4/16/64-QAM) Exact Soft Posterior & Multi-Antenna SIMO-4 Models.

1. Exact Closed-Form Square-QAM Posterior (4-QAM, 16-QAM, 64-QAM):
   For unit-average-power M-QAM (M in {4, 16, 64}), X = X_r + j X_i with independent
   PAM components X_r, X_i in A_sqrtM.
   Given SISO or SIMO-MRC sufficient statistics:
       z = sum_r conj(H_r) * Y_r,   g = sum_r |H_r|^2
   The exact per-axis likelihood is:
       log p(z_r | a) = -(g * a^2 - 2 * z_r * a) / sigma2_eff   (up to constant)
   yielding exact closed-form posterior mean x_bar = E[X|Y,H], second moment e2 = E[|X|^2|Y,H],
   posterior variance v_x = e2 - |x_bar|^2, and normalized confidence conf = |x_bar|^2 / (e2 + eps)!
   Note: For 4-QAM (QPSK), this reduces identically to the tanh formula!

2. SIMO-4 (Nr = 4 receive antennas) Spatial-Delay-Doppler Models:
   - `ChannelMAESIMOReplica`: Faithful multi-antenna replica matching `simo_4_umi_block_1_ps2_p72`
     in `hyperparams/ReconMAE.yaml` (`output_dim=[14, 72, 8]`).
   - `UnifiedDDNetV2SIMO`: Jointly processes all Nr=4 receive antennas (`2*Nr = 8` real/imag
     channels) with shared spatial-delay-Doppler 2D FFT mixing + SNR FiLM!
   - `FullFrameNeuralEMSIMO`: Uses 4-antenna MRC soft-QAM posterior (+6 dB diversity gain!)
     to refine all 4 antenna channels jointly!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_gen import DATA_SYM_INDICES, NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES
from .metrics import complex_to_ri, ri_to_complex
from .round2_models import FiLM2DDelayDopplerBlock, exact_two_symbol_linear_interp


_PAM_CACHE = {}


def get_pam_levels(qam_order: int, device: torch.device) -> torch.Tensor:
    """Return unit-power normalized PAM levels for real/imag axis of square M-QAM."""
    key = (qam_order, str(device))
    if key in _PAM_CACHE:
        return _PAM_CACHE[key]
    if qam_order == 4:
        levels = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float32) / math.sqrt(2.0)
    elif qam_order == 16:
        levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=device, dtype=torch.float32) / math.sqrt(10.0)
    elif qam_order == 64:
        levels = torch.tensor([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], device=device, dtype=torch.float32) / math.sqrt(42.0)
    else:
        raise ValueError(f"Unsupported square QAM order: {qam_order}")
    _PAM_CACHE[key] = levels
    return levels


def generate_qam_frames_np(
    num_samples: int,
    pilots: np.ndarray,
    qam_order: int = 16,
    seed: int = 0,
) -> np.ndarray:
    """Generate unit-power M-QAM (4/16/64) OFDM transmit frames X [N, 14, 72] with fixed QPSK pilots."""
    rng = np.random.default_rng(seed)
    m_side = int(round(math.sqrt(qam_order)))
    raw = np.arange(-(m_side - 1), m_side, 2, dtype=np.float32)
    norm = math.sqrt(2.0 * float(np.mean(raw ** 2)))  # E[|x|^2] = E[x_r^2 + x_i^2] = 1.0
    levels = raw / norm

    re = rng.choice(levels, size=(num_samples, len(DATA_SYM_INDICES), NUM_SUBCARRIERS))
    im = rng.choice(levels, size=(num_samples, len(DATA_SYM_INDICES), NUM_SUBCARRIERS))
    data_syms = (re + 1j * im).astype(np.complex64)

    x_full = np.zeros((num_samples, NUM_SYMBOLS, NUM_SUBCARRIERS), dtype=np.complex64)
    for k, si in enumerate(PILOT_SYM_INDICES):
        x_full[:, si, :] = pilots[k][None, :]
    for di, si in enumerate(DATA_SYM_INDICES):
        x_full[:, si, :] = data_syms[:, di, :]
    return x_full


def qam_soft_posterior(
    y: torch.Tensor,
    h_hat: torch.Tensor,
    pilots: torch.Tensor,
    noise_var: torch.Tensor | float,
    qam_order: int = 4,
    channel_err_var: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Bayes-optimal soft square-QAM posterior for SISO [B,14,72] OR SIMO [B,Nr,14,72]!

    Uses optimal Maximum Ratio Combining (MRC) across all receive antennas:
        z = sum_r conj(H_r) * Y_r,   g = sum_r |H_r|^2.
    For SISO (ndim==3), simply z = conj(H) * Y, g = |H|^2.

    Returns (all shape [B, 14, 72]):
        x_bar:  E[X | Y, H_hat] (complex64)
        x_hard: MAP hard QAM constellation point (complex64)
        v_x:    Var(X | Y, H_hat) = E[|X|^2|Y,H] - |x_bar|^2 (float32)
        conf:   |x_bar|^2 / (E[|X|^2|Y,H] + 1e-6) in [0, 1] (float32)
    """
    is_simo = (y.ndim == 4)
    bsz = y.shape[0]
    dev = y.device
    levels = get_pam_levels(qam_order, dev)  # [L]
    lvl_sq = levels.square()                 # [L]

    if is_simo:
        # y, h_hat: [B, Nr, 14, 72] -> MRC over antenna dim=1
        z = torch.sum(torch.conj(h_hat) * y, dim=1)                         # [B, 14, 72]
        g = torch.sum(h_hat.real.square() + h_hat.imag.square(), dim=1)     # [B, 14, 72]
    else:
        z = torch.conj(h_hat) * y
        g = h_hat.real.square() + h_hat.imag.square()

    if isinstance(noise_var, (int, float)):
        nv = torch.full((bsz, 1, 1), float(noise_var), device=dev, dtype=torch.float32)
    else:
        nv = noise_var.reshape(bsz, 1, 1).to(device=dev, dtype=torch.float32)
    nv_eff = torch.clamp(nv + float(channel_err_var), min=1e-5)

    # Exact log-likelihood per PAM level: -(g * a^2 - 2 * z_r * a) / nv_eff
    # Wait: complex Gaussian likelihood is exp(-|y - h x|^2 / sigma2) = exp(-(g|x|^2 - 2 Re(z^* x))/sigma2)
    # Note: for real part x_r, term is -(g * x_r^2 - 2 * z.real * x_r) / sigma2 (NO factor of 2 in denom since Var(Re(N))=sigma2/2 -> 1/(2*(sigma2/2)) = 1/sigma2!)
    # Double-check QPSK (a = +-1/sqrt(2)): log P(+)/P(-) = (2*z_r*(1/sqrt(2)) - (-2*z_r*(1/sqrt(2)))) / nv = 2*sqrt(2)*z_r/nv -> E[s_r] = tanh(sqrt(2)*z_r/nv)! EXACT!!
    inv_nv = 1.0 / nv_eff.unsqueeze(-1)  # [B, 1, 1, 1]
    logits_r = (2.0 * z.real.unsqueeze(-1) * levels - g.unsqueeze(-1) * lvl_sq) * inv_nv  # [B, 14, 72, L]
    logits_i = (2.0 * z.imag.unsqueeze(-1) * levels - g.unsqueeze(-1) * lvl_sq) * inv_nv  # [B, 14, 72, L]

    prob_r = F.softmax(logits_r, dim=-1)
    prob_i = F.softmax(logits_i, dim=-1)

    m_r = torch.sum(prob_r * levels, dim=-1)
    m_i = torch.sum(prob_i * levels, dim=-1)
    e2_r = torch.sum(prob_r * lvl_sq, dim=-1)
    e2_i = torch.sum(prob_i * lvl_sq, dim=-1)

    x_bar = torch.complex(m_r, m_i).to(torch.complex64)
    e2 = e2_r + e2_i
    x_bar_sq = m_r.square() + m_i.square()
    v_x = torch.clamp(e2 - x_bar_sq, min=0.0)
    conf = torch.clamp(x_bar_sq / (e2 + 1e-6), min=0.0, max=1.0)

    # Hard MAP symbol
    hr = levels[torch.argmax(logits_r, dim=-1)]
    hi = levels[torch.argmax(logits_i, dim=-1)]
    x_hard = torch.complex(hr, hi).to(torch.complex64)

    # Exact known pilots
    p_b = pilots.to(dev).unsqueeze(0).expand(bsz, -1, -1)
    for k, si in enumerate(PILOT_SYM_INDICES):
        x_bar[:, si, :] = p_b[:, k, :]
        x_hard[:, si, :] = p_b[:, k, :]
        v_x[:, si, :] = 0.0
        conf[:, si, :] = 1.0
    return x_bar, x_hard, v_x, conf


def qam_ser_torch(x_true: torch.Tensor, x_hat: torch.Tensor, data_mask: Optional[torch.Tensor] = None) -> float:
    """Exact symbol error rate for arbitrary QAM (tol=1e-3)."""
    err = (torch.abs(x_true.real - x_hat.real) > 1e-3) | (torch.abs(x_true.imag - x_hat.imag) > 1e-3)
    if data_mask is not None:
        m = data_mask.bool()
        if m.ndim == 2:
            m = m.unsqueeze(0).expand_as(err)
        err = err[m]
    return float(err.float().mean().item())


# ---------------------------------------------------------------------------
# SIMO-4 Multi-Antenna Helpers & Models (H in C^{B x Nr x 14 x 72})
# ---------------------------------------------------------------------------

def extract_pilot_ls_simo(y: torch.Tensor, pilots: torch.Tensor) -> torch.Tensor:
    """y: [B, Nr, 14, 72], pilots: [2, 72] -> H_p [B, Nr, 2, 72] complex64."""
    p_idx = list(PILOT_SYM_INDICES)
    y_p = y[:, :, p_idx, :]
    return (y_p / pilots.to(y.device)[None, None, :, :]).to(torch.complex64)


def estimate_noise_var_from_pilots_simo(h_p: torch.Tensor) -> torch.Tensor:
    """Blind per-frame noise variance from SIMO pilot LS H_p [B, Nr, 2, 72] -> [B]."""
    h_delay = torch.fft.ifft(h_p, dim=-1, norm="ortho")  # [B, Nr, 2, 72]
    noise_band = h_delay[:, :, :, 28:52]                 # [B, Nr, 2, 24]
    power = noise_band.real.square() + noise_band.imag.square()
    med = torch.median(power.reshape(h_p.shape[0], -1), dim=-1).values
    return torch.clamp(med / math.log(2.0), min=1e-4, max=5.0)


def simo_to_ri(h: torch.Tensor) -> torch.Tensor:
    """[B, Nr, Ns, Nf] complex -> [B, 2*Nr, Ns, Nf] float32."""
    return torch.cat([h.real, h.imag], dim=1).float()


def ri_to_simo(x: torch.Tensor) -> torch.Tensor:
    """[B, 2*Nr, Ns, Nf] float32 -> [B, Nr, Ns, Nf] complex64."""
    nr = x.shape[1] // 2
    return torch.complex(x[:, :nr].float(), x[:, nr:].float())


def exact_two_symbol_linear_interp_simo(h_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Vectorized exact 2-symbol linear interp for SIMO h_obs [B, Nr, 14, 72], mask [B, 14, 72]."""
    bsz, nr, ns, nf = h_obs.shape
    h_flat = h_obs.reshape(bsz * nr, ns, nf)
    m_flat = mask.unsqueeze(1).expand(bsz, nr, ns, nf).reshape(bsz * nr, ns, nf)
    return exact_two_symbol_linear_interp(h_flat, m_flat).reshape(bsz, nr, ns, nf)


class ChannelMAESIMOReplica(nn.Module):
    """Multi-antenna SIMO-4 replica matching `simo_4_umi_block_1_ps2_p72` in ReconMAE.yaml."""

    def __init__(self, num_rx_ant: int = 4, hidden_size: int = 24, kernel_size: int = 5):
        super().__init__()
        self.nr = num_rx_ant
        self.c = 2 * num_rx_ant  # 8 real/imag channels
        self.d_model = 2 * NUM_SUBCARRIERS  # 144 per channel token (8 tokens!)
        # 1-layer Transformer over C=8 channel tokens
        self.attn = nn.MultiheadAttention(embed_dim=self.d_model, num_heads=2, dropout=0.1, batch_first=True)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, NUM_SUBCARRIERS),
            nn.GELU(),
            nn.Linear(NUM_SUBCARRIERS, self.d_model),
            nn.Dropout(0.1),
        )
        self.ln2 = nn.LayerNorm(self.d_model)

        def make_dec(n_blk):
            pad = kernel_size // 2
            layers = [nn.Conv2d(self.c, hidden_size, kernel_size, padding=pad)]
            for _ in range(n_blk):
                layers.append(_SimpleResBlock(hidden_size, kernel_size))
            layers.append(nn.Conv2d(hidden_size, self.c, kernel_size, padding=pad))
            return nn.Sequential(*layers)

        self.main_decoder = make_dec(4)
        self.aux_decoder = make_dec(2)
        self.pilot_indices = list(PILOT_SYM_INDICES)

    def _encode(self, x_2sym: torch.Tensor) -> torch.Tensor:
        # x_2sym: [B, 2*Nr, 2, 72] -> [B, 2*Nr, 144]
        bsz = x_2sym.shape[0]
        tok = x_2sym.reshape(bsz, self.c, self.d_model)
        a, _ = self.attn(tok, tok, tok, need_weights=False)
        tok = self.ln1(tok + a)
        tok = self.ln2(tok + self.ffn(tok))
        return tok.reshape(bsz, self.c, 2, NUM_SUBCARRIERS)

    def main_branch(self, hp_simo: torch.Tensor) -> torch.Tensor:
        # hp_simo: [B, Nr, 2, 72] complex -> [B, Nr, 14, 72] complex
        bsz = hp_simo.shape[0]
        x_in = simo_to_ri(hp_simo)  # [B, 2*Nr, 2, 72]
        lat = self._encode(x_in)
        grid = torch.zeros((bsz, self.c, NUM_SYMBOLS, NUM_SUBCARRIERS), device=x_in.device, dtype=x_in.dtype)
        grid[:, :, self.pilot_indices[0], :] = lat[:, :, 0, :]
        grid[:, :, self.pilot_indices[1], :] = lat[:, :, 1, :]
        return ri_to_simo(self.main_decoder(grid))

    def aux_branch(self, h_2sym: torch.Tensor, sym_idx: torch.Tensor) -> torch.Tensor:
        bsz = h_2sym.shape[0]
        x_in = simo_to_ri(h_2sym)
        lat = self._encode(x_in)
        grid = torch.zeros((bsz, self.c, NUM_SYMBOLS, NUM_SUBCARRIERS), device=x_in.device, dtype=x_in.dtype)
        b_ar = torch.arange(bsz, device=x_in.device)
        grid[b_ar, :, sym_idx[:, 0], :] = lat[:, :, 0, :]
        grid[b_ar, :, sym_idx[:, 1], :] = lat[:, :, 1, :]
        return ri_to_simo(self.aux_decoder(grid))

    def set_ttt_mode(self, encoder_only: bool = True) -> None:
        for p in self.parameters():
            p.requires_grad = False
        for m in [self.attn, self.ln1, self.ffn, self.ln2]:
            for p in m.parameters():
                p.requires_grad = True
        if not encoder_only:
            for p in self.aux_decoder.parameters():
                p.requires_grad = True


class _SimpleResBlock(nn.Module):
    def __init__(self, hidden: int, k: int = 5):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv2d(hidden, hidden, k, padding=p)
        self.c2 = nn.Conv2d(hidden, hidden, k, padding=p)
        self.ln = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(F.relu(self.c1(x)))
        out = x + h
        return self.ln(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class UnifiedDDNetV2SIMO(nn.Module):
    """SIMO-Nr Joint Spatial-Delay-Doppler Estimator (Track 1 Pilot-Only, Nr=4)."""

    def __init__(self, num_rx_ant: int = 4, channels: int = 48, num_blocks: int = 5, snr_dim: int = 36):
        super().__init__()
        self.nr = num_rx_ant
        c_ri = 2 * num_rx_ant
        self.snr_mlp = nn.Sequential(nn.Linear(1, snr_dim), nn.SiLU(), nn.Linear(snr_dim, snr_dim))
        # Input: [H_masked (2*Nr), H_interp (2*Nr), |H_interp| (Nr), mask (1), sym_coord (1)] = 5*Nr + 2
        self.stem = nn.Conv2d(5 * num_rx_ant + 2, channels, kernel_size=(3, 5), padding=(1, 2))
        self.blocks = nn.ModuleList([FiLM2DDelayDopplerBlock(channels, snr_dim) for _ in range(num_blocks)])
        self.head_norm = nn.GroupNorm(4, channels)
        self.head = nn.Conv2d(channels, c_ri, kernel_size=(3, 3), padding=(1, 1))
        sym_coord = (
            torch.linspace(-1.0, 1.0, NUM_SYMBOLS)
            .view(1, 1, NUM_SYMBOLS, 1)
            .expand(1, 1, NUM_SYMBOLS, NUM_SUBCARRIERS)
            .clone()
        )
        self.register_buffer("sym_coord", sym_coord)

    def forward(self, h_obs_simo: torch.Tensor, mask: torch.Tensor, noise_var: torch.Tensor | float) -> torch.Tensor:
        # h_obs_simo: [B, Nr, 14, 72] complex, mask: [B, 14, 72]
        bsz = h_obs_simo.shape[0]
        dev = h_obs_simo.device
        m = mask.to(device=dev, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0).expand(bsz, -1, -1)
        h_masked = h_obs_simo * m.unsqueeze(1).to(torch.complex64)
        h_interp = exact_two_symbol_linear_interp_simo(h_masked, m)
        mag = torch.sqrt(h_interp.real.square() + h_interp.imag.square() + 1e-6)  # [B, Nr, 14, 72]

        if isinstance(noise_var, (int, float)):
            nv = torch.full((bsz, 1), float(noise_var), device=dev, dtype=torch.float32)
        else:
            nv = noise_var.reshape(bsz, 1).to(device=dev, dtype=torch.float32)
        snr_emb = self.snr_mlp(torch.log10(torch.clamp(nv, min=1e-4, max=10.0)))

        x = torch.cat(
            [simo_to_ri(h_masked), simo_to_ri(h_interp), mag, m.unsqueeze(1), self.sym_coord.expand(bsz, -1, -1, -1)],
            dim=1,
        )
        feat = self.stem(x)
        for blk in self.blocks:
            feat = blk(feat, snr_emb)
        delta = self.head(F.gelu(self.head_norm(feat)))
        return h_interp + ri_to_simo(delta)


class FullFrameNeuralEMSIMO(nn.Module):
    """SIMO-Nr Track 2 Full-Frame Residual Neural-EM exploiting 4-antenna MRC soft symbols."""

    def __init__(self, num_rx_ant: int = 4, channels: int = 48, num_blocks: int = 5, snr_dim: int = 36):
        super().__init__()
        self.nr = num_rx_ant
        c_ri = 2 * num_rx_ant
        self.snr_mlp = nn.Sequential(nn.Linear(1, snr_dim), nn.SiLU(), nn.Linear(snr_dim, snr_dim))
        # Input: [H_init (2*Nr), H_soft (2*Nr), innov (2*Nr), conf (1), pilot_mask (1), sym_coord (1)] = 6*Nr + 3
        self.stem = nn.Conv2d(6 * num_rx_ant + 3, channels, kernel_size=(3, 5), padding=(1, 2))
        self.blocks = nn.ModuleList([FiLM2DDelayDopplerBlock(channels, snr_dim) for _ in range(num_blocks)])
        self.head_norm = nn.GroupNorm(4, channels)
        self.head = nn.Conv2d(channels, c_ri, kernel_size=(3, 3), padding=(1, 1))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        sym_coord = (
            torch.linspace(-1.0, 1.0, NUM_SYMBOLS)
            .view(1, 1, NUM_SYMBOLS, 1)
            .expand(1, 1, NUM_SYMBOLS, NUM_SUBCARRIERS)
            .clone()
        )
        self.register_buffer("sym_coord", sym_coord)

    def forward(
        self,
        h_init: torch.Tensor,
        h_soft: torch.Tensor,
        conf: torch.Tensor,
        pilot_mask: torch.Tensor,
        noise_var: torch.Tensor | float,
    ) -> torch.Tensor:
        bsz = h_init.shape[0]
        dev = h_init.device
        pm = pilot_mask.to(device=dev, dtype=torch.float32)
        if pm.ndim == 2:
            pm = pm.unsqueeze(0).expand(bsz, -1, -1)
        c_f = conf.to(device=dev, dtype=torch.float32)  # [B, 14, 72]
        innov = h_soft - c_f.unsqueeze(1).to(torch.complex64) * h_init

        if isinstance(noise_var, (int, float)):
            nv = torch.full((bsz, 1), float(noise_var), device=dev, dtype=torch.float32)
        else:
            nv = noise_var.reshape(bsz, 1).to(device=dev, dtype=torch.float32)
        snr_emb = self.snr_mlp(torch.log10(torch.clamp(nv, min=1e-4, max=10.0)))

        x = torch.cat(
            [
                simo_to_ri(h_init),
                simo_to_ri(h_soft),
                simo_to_ri(innov),
                c_f.unsqueeze(1),
                pm.unsqueeze(1),
                self.sym_coord.expand(bsz, -1, -1, -1),
            ],
            dim=1,
        )
        feat = self.stem(x)
        for blk in self.blocks:
            feat = blk(feat, snr_emb)
        delta = self.head(F.gelu(self.head_norm(feat)))
        return h_init + ri_to_simo(delta)
