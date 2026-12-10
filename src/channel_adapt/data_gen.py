"""Exact Sionna 1.0.1 OFDM dataset generator matching ChannelMAE (INFOCOM 2026).

Communication model:
    Y = H * X + N,  H, X, Y, N in C^{14 x 72}
    SISO-OFDM, Ns=14 symbols, Nf=72 subcarriers, df=30 kHz, fc=2.1 GHz (RT) / 3.0 GHz (3GPP)
    3GPP-aligned block pilots at symbol indices [3, 10], all 72 subcarriers (Nsp=2, Nfp=72)
    4-QAM (QPSK, unit power), 5G LDPC code rate 658/1024 (k=1110, n=1728).

Strict anti-leakage guarantee for Ray-Tracing (rt0..rt4):
    Unlike random sampling with replacement across all CIRs, we explicitly partition
    the CIR pool into disjoint `train`/`online` (75%) and `test` (25%) index sets
    before generating OFDM channels, preventing any CIR memorization leakage.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np


PILOT_SYM_INDICES = (3, 10)
NUM_SYMBOLS = 14
NUM_SUBCARRIERS = 72
SUBCARRIER_SPACING = 30e3
CODERATE = 658 / 1024
NUM_BITS_PER_SYMBOL = 2
DATA_SYM_INDICES = tuple(i for i in range(NUM_SYMBOLS) if i not in PILOT_SYM_INDICES)


def build_pilot_mask(
    num_symbols: int = NUM_SYMBOLS,
    num_subcarriers: int = NUM_SUBCARRIERS,
    pilot_indices: Sequence[int] = PILOT_SYM_INDICES,
) -> np.ndarray:
    mask = np.zeros((num_symbols, num_subcarriers), dtype=bool)
    for idx in pilot_indices:
        mask[idx, :] = True
    return mask


def generate_fixed_pilots(seed: int = 0) -> np.ndarray:
    """Deterministic unit-power QPSK pilots [2, 72] matching Sionna QAMSource."""
    rng = np.random.default_rng(seed)
    re = rng.choice([-1.0, 1.0], size=(len(PILOT_SYM_INDICES), NUM_SUBCARRIERS))
    im = rng.choice([-1.0, 1.0], size=(len(PILOT_SYM_INDICES), NUM_SUBCARRIERS))
    return ((re + 1j * im) / np.sqrt(2.0)).astype(np.complex64)


def _load_rt_cir_split(
    rt_root: Path,
    scenario: str,
    split: str,
    split_seed: int = 2026,
    test_frac: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load RT CIR arrays (a, tau) with a deterministic disjoint train/online vs test split."""
    scen_dir = rt_root / scenario
    with open(scen_dir / "a.pkl", "rb") as f:
        a = np.asarray(pickle.load(f), dtype=np.complex64)
    with open(scen_dir / "tau.pkl", "rb") as f:
        tau = np.asarray(pickle.load(f), dtype=np.float32)

    n_total = a.shape[0]
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_total)
    n_test = int(round(n_total * test_frac))
    if split == "test":
        idx = perm[:n_test]
    elif split in ("train", "online"):
        idx = perm[n_test:]
    elif split == "all":
        idx = perm
    else:
        raise ValueError(f"Unknown RT split: {split}")
    return a[idx], tau[idx]


def _cir_to_ofdm_channel_np(
    a: np.ndarray,
    tau: np.ndarray,
    num_subcarriers: int = NUM_SUBCARRIERS,
    subcarrier_spacing: float = SUBCARRIER_SPACING,
    normalize_channel: bool = True,
) -> np.ndarray:
    """Exact OFDM channel frequency response from Sionna RT CIR (a, tau).

    Matches sionna.phy.channel.cir_to_ofdm_channel + normalize_channel=True:
        H[b, t, f] = sum_p a[b, p, t] * exp(-j * 2*pi * f_k * tau[b, p])
    where f_k are FFT-centered subcarrier frequencies (-N/2 .. N/2-1) * df.
    a shape: [B, 1, 1, 1, 1, P, Ns] -> [B, P, Ns]
    tau shape: [B, 1, 1, P] -> [B, P]
    """
    a_s = np.squeeze(a, axis=(1, 2, 3, 4))  # [B, P, Ns]
    tau_s = np.squeeze(tau, axis=(1, 2))    # [B, P]
    freqs = (np.arange(num_subcarriers, dtype=np.float32) - num_subcarriers // 2) * np.float32(subcarrier_spacing)
    # phase: [B, P, Nf]
    phase = np.exp(-2j * np.pi * tau_s[:, :, None] * freqs[None, None, :]).astype(np.complex64)
    # H: [B, Ns, Nf] = sum_p a_s[b, p, t] * phase[b, p, f]
    h = np.einsum("bpt,bpf->btf", a_s, phase, optimize=True).astype(np.complex64)
    if normalize_channel:
        # Per-sample power normalization matching Sionna GenerateOFDMChannel(normalize_channel=True)
        pwr = np.mean(h.real * h.real + h.imag * h.imag, axis=(1, 2), keepdims=True)
        h = h / np.sqrt(np.maximum(pwr, 1e-12)).astype(np.float32)
    return h


def generate_ldpc_qpsk_frames(
    num_samples: int,
    pilots: np.ndarray,
    seed: int = 0,
    use_ldpc: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Generate full OFDM transmit frames X [N, 14, 72] with LDPC 5G coded 4-QAM data + pilots.

    Returns (X, info_bits) where info_bits is [N, k] float32 if use_ldpc else None.
    """
    n_data_re = len(DATA_SYM_INDICES) * NUM_SUBCARRIERS  # 864
    n_bits = n_data_re * NUM_BITS_PER_SYMBOL              # 1728
    k_bits = int(CODERATE * n_bits)                       # 1110

    rng = np.random.default_rng(seed)
    info_bits = None

    if use_ldpc:
        import tensorflow as tf
        from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
        from sionna.phy.mapping import Mapper

        with tf.device("/CPU:0"):
            encoder = LDPC5GEncoder(k_bits, n_bits)
            mapper = Mapper("qam", NUM_BITS_PER_SYMBOL)
            b_np = rng.integers(0, 2, size=(num_samples, k_bits), dtype=np.int32).astype(np.float32)
            info_bits = b_np
            # Encode in chunks to keep memory modest
            syms_list = []
            chunk = 2000
            for s in range(0, num_samples, chunk):
                b_tf = tf.constant(b_np[s : s + chunk], dtype=tf.float32)
                c_tf = encoder(b_tf)
                x_tf = mapper(c_tf)  # [chunk, 864] complex64
                syms_list.append(x_tf.numpy())
            data_syms = np.concatenate(syms_list, axis=0).reshape(num_samples, len(DATA_SYM_INDICES), NUM_SUBCARRIERS)
    else:
        re = rng.choice([-1.0, 1.0], size=(num_samples, len(DATA_SYM_INDICES), NUM_SUBCARRIERS))
        im = rng.choice([-1.0, 1.0], size=(num_samples, len(DATA_SYM_INDICES), NUM_SUBCARRIERS))
        data_syms = ((re + 1j * im) / np.sqrt(2.0)).astype(np.complex64)

    x_full = np.zeros((num_samples, NUM_SYMBOLS, NUM_SUBCARRIERS), dtype=np.complex64)
    for k_idx, sym_i in enumerate(PILOT_SYM_INDICES):
        x_full[:, sym_i, :] = pilots[k_idx][None, :]
    for d_idx, sym_i in enumerate(DATA_SYM_INDICES):
        x_full[:, sym_i, :] = data_syms[:, d_idx, :]
    return x_full, info_bits


def sample_sionna_3gpp_channels(
    scenario: str,
    num_samples: int,
    ue_speed: float,
    carrier_frequency: float = 3.0e9,
    batch_size: int = 200,
    seed: int = 0,
    los: bool = False,
) -> np.ndarray:
    """Sample normalized OFDM channels H [N, 14, 72] directly from Sionna 1.0.1 3GPP models."""
    import tensorflow as tf
    from sionna.phy.ofdm import ResourceGrid
    from sionna.phy.channel import GenerateOFDMChannel, gen_single_sector_topology
    from sionna.phy.channel.tr38901 import UMi, UMa, RMa, TDL, Antenna

    tf.random.set_seed(seed)
    np.random.seed(seed)

    with tf.device("/CPU:0"):
        ue_ant = Antenna("single", "V", "omni", carrier_frequency=carrier_frequency)
        bs_ant = Antenna("single", "V", "omni", carrier_frequency=carrier_frequency)

        scen_l = scenario.lower()
        if scen_l == "uma":
            cm = UMa(
                carrier_frequency=carrier_frequency,
                o2i_model="low",
                ut_array=ue_ant,
                bs_array=bs_ant,
                direction="uplink",
                enable_pathloss=False,
                enable_shadow_fading=False,
            )
            use_topo = True
        elif scen_l == "umi":
            cm = UMi(
                carrier_frequency=carrier_frequency,
                o2i_model="low",
                ut_array=ue_ant,
                bs_array=bs_ant,
                direction="uplink",
                enable_pathloss=False,
                enable_shadow_fading=False,
            )
            use_topo = True
        elif scen_l == "rma":
            cm = RMa(
                carrier_frequency=carrier_frequency,
                ut_array=ue_ant,
                bs_array=bs_ant,
                direction="uplink",
                enable_pathloss=False,
                enable_shadow_fading=False,
            )
            use_topo = True
        elif scen_l == "tdl-c":
            cm = TDL(
                model="C",
                carrier_frequency=carrier_frequency,
                num_rx_ant=1,
                num_tx_ant=1,
                delay_spread=1000e-9,
                min_speed=ue_speed,
                max_speed=ue_speed,
            )
            use_topo = False
        elif scen_l == "tdl-a":
            cm = TDL(
                model="A",
                carrier_frequency=carrier_frequency,
                num_rx_ant=1,
                num_tx_ant=1,
                delay_spread=300e-9,
                min_speed=ue_speed,
                max_speed=ue_speed,
            )
            use_topo = False
        else:
            raise ValueError(f"Unsupported 3GPP scenario: {scenario}")

        rg = ResourceGrid(
            num_ofdm_symbols=NUM_SYMBOLS,
            fft_size=NUM_SUBCARRIERS,
            subcarrier_spacing=SUBCARRIER_SPACING,
            num_tx=1,
            num_streams_per_tx=1,
        )
        gen = GenerateOFDMChannel(cm, rg, normalize_channel=True)

        out = []
        done = 0
        while done < num_samples:
            bt = min(batch_size, num_samples - done)
            if use_topo:
                topo = gen_single_sector_topology(
                    bt,
                    1,
                    max_ut_velocity=ue_speed,
                    min_ut_velocity=ue_speed,
                    scenario=scen_l,
                )
                cm.set_topology(*topo, los=los)
            h_tf = gen(bt)  # [bt, 1, 1, 1, 1, 14, 72]
            out.append(h_tf.numpy()[:, 0, 0, 0, 0, :, :].astype(np.complex64))
            done += bt
    return np.concatenate(out, axis=0)


def sample_rt_channels(
    rt_root: Path,
    scenario: str,
    num_samples: int,
    split: str,
    seed: int = 0,
    split_seed: int = 2026,
) -> np.ndarray:
    """Sample normalized OFDM channels H [N, 14, 72] from disjoint RT CIR split."""
    a_pool, tau_pool = _load_rt_cir_split(rt_root, scenario, split=split, split_seed=split_seed)
    rng = np.random.default_rng(seed)
    n_pool = a_pool.shape[0]
    if num_samples <= n_pool and split == "test":
        idx = rng.choice(n_pool, size=num_samples, replace=False)
    else:
        idx = rng.integers(0, n_pool, size=num_samples)

    out = []
    chunk = 1000
    for s in range(0, num_samples, chunk):
        cidx = idx[s : s + chunk]
        out.append(_cir_to_ofdm_channel_np(a_pool[cidx], tau_pool[cidx], normalize_channel=True))
    return np.concatenate(out, axis=0)


def apply_awgn_np(
    h: np.ndarray,
    x: np.ndarray,
    snr_db_per_sample: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Apply Y = H * X + N with N ~ CN(0, 10^(-snr_db/10))."""
    rng = np.random.default_rng(seed)
    noise_var = np.power(10.0, -snr_db_per_sample.astype(np.float32) / 10.0)
    std = np.sqrt(noise_var / 2.0)[:, None, None]
    n_real = rng.standard_normal(h.shape).astype(np.float32)
    n_imag = rng.standard_normal(h.shape).astype(np.float32)
    noise = (n_real + 1j * n_imag) * std
    return (h * x + noise).astype(np.complex64)


def save_dataset_h5(
    path: Path,
    h: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    snr_db: np.ndarray,
    pilots: np.ndarray,
    meta: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("h", data=h.astype(np.complex64))
        hf.create_dataset("x", data=x.astype(np.complex64))
        hf.create_dataset("y", data=y.astype(np.complex64))
        hf.create_dataset("snr_db", data=snr_db.astype(np.float32))
        hf.create_dataset("pilots", data=pilots.astype(np.complex64))
        hf.attrs["meta_json"] = json.dumps(meta)


def load_dataset_h5(path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(path, "r") as hf:
        out = {
            "h": hf["h"][:],
            "x": hf["x"][:],
            "y": hf["y"][:],
            "snr_db": hf["snr_db"][:],
            "pilots": hf["pilots"][:],
            "meta": json.loads(hf.attrs["meta_json"]),
        }
    return out
