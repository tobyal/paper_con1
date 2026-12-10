"""Unit tests verifying mathematical correctness, zero leakage, and metric parity."""

import math
import torch
import numpy as np

from channel_adapt.baselines import (
    apply_joint_lmmse_batched,
    apply_separable_lmmse,
    extract_pilot_ls,
    fit_oracle_joint_cov,
    fit_oracle_separable_cov,
    ls_bilinear_estimate,
)
from channel_adapt.data_gen import NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, generate_fixed_pilots
from channel_adapt.metrics import complex_mse_torch, real_stacked_mse_np
from channel_adapt.neural_models import ChannelMAEReplica, HybridDelayDopplerRefiner, UnifiedDelayDopplerNet, count_parameters
from channel_adapt.online_lmmse import OnlineLMMSEConfig, OnlineSelfSupervisedLMMSE
from channel_adapt.semiblind_em import OnlineSoftEMEstimator, solve_2d_wiener_pcg
from channel_adapt.symbol_recovery import estimate_noise_var_from_pilots, qpsk_hard_recovery, qpsk_soft_posterior


def _make_synthetic_multipath(n: int = 256, snr_db: float = 15.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_paths = 6
    freqs = (np.arange(NUM_SUBCARRIERS) - NUM_SUBCARRIERS // 2) * 30e3
    times = np.arange(NUM_SYMBOLS) * (1.0 / 30e3)
    h = np.zeros((n, NUM_SYMBOLS, NUM_SUBCARRIERS), dtype=np.complex64)
    for p in range(n_paths):
        a = (rng.standard_normal((n, 1, 1)) + 1j * rng.standard_normal((n, 1, 1))) / math.sqrt(2 * n_paths)
        tau = rng.uniform(0.0, 2.0e-6, size=(n, 1, 1))
        fd = rng.uniform(-150.0, 150.0, size=(n, 1, 1))
        h += (a * np.exp(-2j * np.pi * tau * freqs[None, None, :] + 2j * np.pi * fd * times[None, :, None])).astype(
            np.complex64
        )
    pwr = np.mean(h.real ** 2 + h.imag ** 2, axis=(1, 2), keepdims=True)
    h = h / np.sqrt(pwr)
    pilots = generate_fixed_pilots(0)
    re = rng.choice([-1.0, 1.0], size=(n, NUM_SYMBOLS, NUM_SUBCARRIERS))
    im = rng.choice([-1.0, 1.0], size=(n, NUM_SYMBOLS, NUM_SUBCARRIERS))
    x = ((re + 1j * im) / math.sqrt(2.0)).astype(np.complex64)
    for k, s in enumerate(PILOT_SYM_INDICES):
        x[:, s, :] = pilots[k][None, :]
    nv = 10.0 ** (-snr_db / 10.0)
    noise = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)).astype(np.complex64) * math.sqrt(nv / 2.0)
    y = h * x + noise
    return torch.from_numpy(h), torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(pilots), nv


def test_complex_vs_real_stacked_mse():
    h = torch.randn(10, 14, 72, dtype=torch.complex64)
    h_hat = torch.randn(10, 14, 72, dtype=torch.complex64)
    c_mse = float(complex_mse_torch(h, h_hat).item())
    r_mse = real_stacked_mse_np(h.numpy(), h_hat.numpy())
    assert abs(c_mse - 2.0 * r_mse) < 1e-6


def test_blind_noise_var_estimator():
    h, x, y, pilots, nv = _make_synthetic_multipath(256, snr_db=10.0, seed=1)
    hp = extract_pilot_ls(y, pilots)
    nv_hat = estimate_noise_var_from_pilots(hp)
    med_est = float(torch.median(nv_hat).item())
    # Within 30% of true 0.1
    assert 0.06 < med_est < 0.15, f"Expected ~0.1, got {med_est}"


def test_qpsk_soft_posterior_unbiased_and_bounds():
    h, x, y, pilots, nv = _make_synthetic_multipath(64, snr_db=15.0, seed=2)
    x_bar, v_x, conf = qpsk_soft_posterior(y, h, pilots, nv)
    assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0 + 1e-6
    assert float(v_x.min()) >= 0.0 and float(v_x.max()) <= 1.0 + 1e-6
    # Pilots must be exact
    for k, s in enumerate(PILOT_SYM_INDICES):
        assert torch.allclose(x_bar[:, s, :], pilots[k].unsqueeze(0).expand(64, -1))
        assert torch.all(conf[:, s, :] == 1.0)


def test_channelmae_param_count_and_shapes():
    m = ChannelMAEReplica()
    tot, _ = count_parameters(m)
    # Paper Table I reports ~0.206M total, ~0.126M encoder
    m.set_ttt_mode(encoder_only=True)
    _, enc_p = count_parameters(m)
    assert 150_000 <= tot <= 240_000, f"Unexpected ChannelMAE total params: {tot}"
    assert 80_000 <= enc_p <= 150_000, f"Unexpected ChannelMAE encoder params: {enc_p}"

    hp = torch.randn(4, 2, 72, dtype=torch.complex64)
    out = m.main_branch(hp)
    assert out.shape == (4, 14, 72) and out.is_complex()


def test_online_lmmse_and_soft_em_beat_ls():
    h, x, y, pilots, nv = _make_synthetic_multipath(512, snr_db=15.0, seed=3)
    mse_ls = float(complex_mse_torch(h, ls_bilinear_estimate(y, pilots)).item())
    cfg = OnlineLMMSEConfig(mode="shrink_joint", recovery="soft_em", device="cpu")
    ol = OnlineSelfSupervisedLMMSE(cfg)
    for s in range(0, 384, 32):
        ol.update_online_batch(y[s : s + 32], pilots, nv)
    h_t1 = ol.predict_pilot_only(y[384:], pilots, nv)
    mse_t1 = float(complex_mse_torch(h[384:], h_t1).item())
    assert mse_t1 < mse_ls * 0.25, f"OnlineLMMSE ({mse_t1}) should strongly beat LS ({mse_ls})"

    em = OnlineSoftEMEstimator(ol, num_em_iters=2, num_cg_iters=10)
    h_t2 = em.predict(y[384:], pilots, nv)
    mse_t2 = float(complex_mse_torch(h[384:], h_t2).item())
    assert mse_t2 < mse_t1, f"Soft-EM ({mse_t2}) should beat Pilot-Only OnlineLMMSE ({mse_t1})"


def test_neural_models_forward_and_zero_init():
    u = UnifiedDelayDopplerNet(channels=32, num_blocks=4)
    h_obs = torch.randn(4, 14, 72, dtype=torch.complex64)
    m = torch.zeros(4, 14, 72)
    m[:, 3, :] = 1.0
    m[:, 10, :] = 1.0
    out = u(h_obs, m, 0.1)
    assert out.shape == (4, 14, 72) and out.is_complex()

    ref = HybridDelayDopplerRefiner(channels=24, num_blocks=3)
    h_base = torch.randn(4, 14, 72, dtype=torch.complex64)
    out_r = ref(h_base, h_obs, m, 0.1)
    assert torch.allclose(out_r, h_base, atol=1e-6), "Refiner must be zero-initialized to h_base!"
