"""Unit tests for Round 4 extensions: 4/16/64-QAM soft posterior, SIMO-4 MRC, and FastAutoGate."""

import math
import numpy as np
import torch

from channel_adapt.data_gen import NUM_SUBCARRIERS, NUM_SYMBOLS, PILOT_SYM_INDICES, generate_fixed_pilots
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    compute_pilot_temporal_corr,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.qam_and_simo import (
    ChannelMAESIMOReplica,
    FullFrameNeuralEMSIMO,
    UnifiedDDNetV2SIMO,
    generate_qam_frames_np,
    qam_ser_torch,
    qam_soft_posterior,
)
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2
from channel_adapt.symbol_recovery import qpsk_soft_posterior


def test_qam4_matches_qpsk_soft_posterior_exactly():
    torch.manual_seed(0)
    pilots = torch.from_numpy(generate_fixed_pilots(0))
    h = (torch.randn(8, 14, 72) + 1j * torch.randn(8, 14, 72)).to(torch.complex64) / math.sqrt(2.0)
    x = torch.from_numpy(generate_qam_frames_np(8, pilots.numpy(), qam_order=4, seed=1))
    nv = 0.1
    y = h * x + (torch.randn(8, 14, 72) + 1j * torch.randn(8, 14, 72)).to(torch.complex64) * math.sqrt(nv / 2.0)

    xb1, vx1, cf1 = qpsk_soft_posterior(y, h, pilots, nv)
    xb2, xh2, vx2, cf2 = qam_soft_posterior(y, h, pilots, nv, qam_order=4)
    assert torch.allclose(xb1, xb2, atol=1e-4)
    assert torch.allclose(vx1, vx2, atol=1e-4)
    assert torch.allclose(cf1, cf2, atol=1e-4)


def test_qam16_and_qam64_unit_power_and_high_snr_recovery():
    pilots = torch.from_numpy(generate_fixed_pilots(0))
    for order in (16, 64):
        x = torch.from_numpy(generate_qam_frames_np(64, pilots.numpy(), qam_order=order, seed=order))
        pwr = float(torch.mean(x.real.square() + x.imag.square()).item())
        assert abs(pwr - 1.0) < 0.03, f"Expected unit power for {order}-QAM, got {pwr}"

        h = torch.ones_like(x)
        nv = 1e-4  # 40 dB -> near-zero SER
        y = h * x + (torch.randn_like(x.real) + 1j * torch.randn_like(x.real)).to(torch.complex64) * math.sqrt(nv / 2.0)
        xb, xh, vx, cf = qam_soft_posterior(y, h, pilots, nv, qam_order=order)
        assert qam_ser_torch(x, xh) < 1e-4
        assert float(cf.mean()) > 0.99


def test_simo4_mrc_and_models_forward():
    torch.manual_seed(1)
    pilots = torch.from_numpy(generate_fixed_pilots(0))
    h = (torch.randn(4, 4, 14, 72) + 1j * torch.randn(4, 4, 14, 72)).to(torch.complex64) / math.sqrt(2.0)
    x = torch.from_numpy(generate_qam_frames_np(4, pilots.numpy(), qam_order=16, seed=2))
    nv = 0.05
    y = h * x.unsqueeze(1) + (torch.randn_like(h.real) + 1j * torch.randn_like(h.real)).to(torch.complex64) * math.sqrt(nv / 2.0)

    # MRC with 4 antennas should have much lower SER than single antenna
    _, xh_simo, _, _ = qam_soft_posterior(y, h, pilots, nv, qam_order=16)
    _, xh_siso, _, _ = qam_soft_posterior(y[:, 0], h[:, 0], pilots, nv, qam_order=16)
    assert qam_ser_torch(x, xh_simo) < qam_ser_torch(x, xh_siso)

    # Check SIMO model shapes and zero-init
    cmae = ChannelMAESIMOReplica(num_rx_ant=4)
    hp = y[:, :, [3, 10], :] / pilots[None, None, :, :]
    assert cmae.main_branch(hp).shape == (4, 4, 14, 72)

    t1 = UnifiedDDNetV2SIMO(num_rx_ant=4, channels=32, num_blocks=2)
    t2 = FullFrameNeuralEMSIMO(num_rx_ant=4, channels=32, num_blocks=2)
    mask = torch.zeros(4, 14, 72)
    mask[:, 3, :] = 1.0
    mask[:, 10, :] = 1.0
    h0 = t1(h, mask, nv)
    assert h0.shape == (4, 4, 14, 72)
    h1 = t2(h0, h0, torch.ones(4, 14, 72), mask, nv)
    assert torch.allclose(h1, h0, atol=1e-6), "SIMO FullFrameNeuralEM must be zero-initialized!"


def test_fast_autogate_smoke_siso_and_simo():
    torch.manual_seed(2)
    pilots = torch.from_numpy(generate_fixed_pilots(0))
    h = torch.ones(32, 14, 72, dtype=torch.complex64)
    x = torch.from_numpy(generate_qam_frames_np(32, pilots.numpy(), qam_order=16, seed=3))
    y = h * x + (torch.randn(32, 14, 72) + 1j * torch.randn(32, 14, 72)).to(torch.complex64) * 0.1
    snr = torch.full((32,), 20.0)
    t1 = UnifiedDDNetV2(channels=16, num_blocks=2, snr_dim=16)
    t2 = FullFrameNeuralEMNet(channels=16, num_blocks=2, snr_dim=16)
    off_stats = compute_offline_pilot_stats(h)
    cfg = FastAutoGateConfig(qam_order=16, batch_size=16, use_bf16=False, device="cpu")
    out = run_online_fast_autogate(t1, t2, y, h, snr, pilots, off_stats, cfg)
    assert len(out["batch_mses_t1"]) == 2
    assert out["n_t1_upd"] >= 1


def test_fast_autogate_pure_refinement_equals_alpha_one():
    """Verify pure_refine_t1=True is mathematically identical to alpha=1.0 in hybrid supervision."""
    torch.manual_seed(7)
    pilots = torch.from_numpy(generate_fixed_pilots(0))
    h = (torch.randn(32, 14, 72) + 1j * torch.randn(32, 14, 72)).to(torch.complex64) / math.sqrt(2.0)
    x = torch.from_numpy(generate_qam_frames_np(32, pilots.numpy(), qam_order=4, seed=7))
    y = h * x + (torch.randn(32, 14, 72) + 1j * torch.randn(32, 14, 72)).to(torch.complex64) * 0.2
    snr = torch.full((32,), 10.0)
    t1 = UnifiedDDNetV2(channels=16, num_blocks=2, snr_dim=16)
    t2 = FullFrameNeuralEMNet(channels=16, num_blocks=2, snr_dim=16)
    off_stats = compute_offline_pilot_stats(h)

    cfg_pure = FastAutoGateConfig(
        sup_source="t2", pure_refine_t1=True, refine_tau=0.18, t2_policy="never",
        conf_gate=0.0, batch_size=16, use_bf16=False, mask_strategy="fixed_pilot_snr", device="cpu",
    )
    cfg_alpha1 = FastAutoGateConfig(
        sup_source="t2", pure_refine_t1=False, refine_tau=1e-9, t2_policy="never",
        conf_gate=0.0, batch_size=16, use_bf16=False, mask_strategy="fixed_pilot_snr", device="cpu",
    )

    torch.manual_seed(123)
    np.random.seed(123)
    out_pure = run_online_fast_autogate(t1, t2, y, h, snr, pilots, off_stats, cfg_pure)

    torch.manual_seed(123)
    np.random.seed(123)
    out_alpha1 = run_online_fast_autogate(t1, t2, y, h, snr, pilots, off_stats, cfg_alpha1)

    assert out_pure["n_t1_upd"] == out_alpha1["n_t1_upd"] == 2
    for p1, p2 in zip(out_pure["t1_model"].parameters(), out_alpha1["t1_model"].parameters()):
        assert torch.allclose(p1, p2, atol=1e-5), "pure_refine_t1=True must match alpha=1.0 hybrid limit!"
