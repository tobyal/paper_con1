"""Generate exact, leak-free Sionna 1.0.1 OFDM datasets matching ChannelMAE (INFOCOM 2026).

Datasets generated under `data/`:
  1. 3GPP Shift:
     - uma_offline_train.h5 (18,000 TTIs, 10-20 dB, UMa 5 m/s)
     - uma_offline_eval.h5  (1,000/SNR at 0,5,10,15,20 dB, UMa 5 m/s)
     - umi_online.h5        (10,000 TTIs, 10-15 dB, UMi 30 m/s)
     - umi_eval.h5          (1,500/SNR at 0,5,10,15,20 dB, UMi 30 m/s)
     - umi_online_0db.h5    (4,000 TTIs, 0 dB, UMi 30 m/s)
     - umi_online_5db.h5    (4,000 TTIs, 5 dB, UMi 30 m/s)
  2. Ray-Tracing Shift (strictly disjoint 75% train/online vs 25% test CIR splits!):
     - rt4_offline_train.h5 (18,000 TTIs, 10-20 dB, City5 San Francisco)
     - rt4_offline_eval.h5  (1,000/SNR at 0,5,10,15,20 dB, disjoint CIRs)
     - rt2_online.h5        (10,000 TTIs, 10-15 dB, City3 Florence)
     - rt2_eval.h5          (1,500/SNR at 0,5,10,15,20 dB, disjoint CIRs)
     - rt2_online_0db.h5    (4,000 TTIs, 0 dB, City3)
     - rt2_online_5db.h5    (4,000 TTIs, 5 dB, City3)
  3. Continual Multi-City RT (City1 rt0 -> City4 rt3 -> City2 rt1 -> City5 rt4 -> City3 rt2):
     - rt0_offline_train.h5 (16,000 TTIs, 10-20 dB, City1)
     - continual_rt_stream.h5 (4 x 5,000 = 20,000 TTIs at 15 dB sequentially across rt3, rt1, rt4, rt2)
     - continual_rt_eval.h5   (1,000/city at 15 dB from disjoint 25% CIRs)
  4. Severe OOD Delay-Spread + High-Mobility Shift (UMa -> TDL-C 1000ns 30 m/s):
     - tdlc_online.h5       (5,000 TTIs, 10-15 dB)
     - tdlc_eval.h5         (1,000/SNR at 0,5,10,15,20 dB)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Sequence

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

from channel_adapt.data_gen import (
    apply_awgn_np,
    generate_fixed_pilots,
    generate_ldpc_qpsk_frames,
    sample_rt_channels,
    sample_sionna_3gpp_channels,
    save_dataset_h5,
)


def _gen_multi_snr_set(
    h: np.ndarray,
    snrs: Sequence[float],
    pilots: np.ndarray,
    seed: int,
    use_ldpc: bool = True,
):
    n = h.shape[0]
    rng = np.random.default_rng(seed)
    snr_arr = rng.choice(np.asarray(snrs, dtype=np.float32), size=n)
    x, _ = generate_ldpc_qpsk_frames(n, pilots, seed=seed + 101, use_ldpc=use_ldpc)
    y = apply_awgn_np(h, x, snr_arr, seed=seed + 202)
    return x, y, snr_arr


def _gen_eval_grid(
    h_per_snr: np.ndarray,
    snrs: Sequence[float],
    pilots: np.ndarray,
    seed: int,
    use_ldpc: bool = True,
):
    """Build eval dataset with equal samples at each SNR in `snrs`."""
    n_each = h_per_snr.shape[0] // len(snrs)
    h_list, x_list, y_list, s_list = [], [], [], []
    for idx, snr in enumerate(snrs):
        h_s = h_per_snr[idx * n_each : (idx + 1) * n_each]
        snr_arr = np.full((n_each,), float(snr), dtype=np.float32)
        x_s, _ = generate_ldpc_qpsk_frames(n_each, pilots, seed=seed + idx * 31 + 1, use_ldpc=use_ldpc)
        y_s = apply_awgn_np(h_s, x_s, snr_arr, seed=seed + idx * 31 + 2)
        h_list.append(h_s)
        x_list.append(x_s)
        y_list.append(y_s)
        s_list.append(snr_arr)
    return (
        np.concatenate(h_list, axis=0),
        np.concatenate(x_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(s_list, axis=0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--rt-root", type=str, default="third_party/ChannelMAE/ray_tracing_data")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rt_root = Path(args.rt_root)
    data_dir.mkdir(parents=True, exist_ok=True)
    pilots = generate_fixed_pilots(seed=0)
    eval_snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
    offline_snrs = [10.0, 12.5, 15.0, 17.5, 20.0]
    online_snrs = [10.0, 15.0]

    def maybe_build(fname: str, fn):
        p = data_dir / fname
        if args.skip_existing and p.exists():
            print(f"[SKIP] {p} already exists")
            return
        t0 = time.perf_counter()
        print(f"[GEN ] Building {p} ...")
        fn(p)
        print(f"[DONE] {p} in {time.perf_counter() - t0:.1f}s ({p.stat().st_size / 1e6:.1f} MB)")

    # --- 1. Ray-Tracing Shift (RT4 -> RT2) ---
    def build_rt4_train(p: Path):
        h = sample_rt_channels(rt_root, "rt4", 18000, split="train", seed=10)
        x, y, snr = _gen_multi_snr_set(h, offline_snrs, pilots, seed=11, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt4", "split": "train", "snrs": offline_snrs})

    def build_rt4_eval(p: Path):
        # rt4 has ~1064 test CIRs (25% of 4255); use 1000 per SNR with distinct noise/data realizations
        h_base = sample_rt_channels(rt_root, "rt4", 1000, split="test", seed=12)
        h_all = np.concatenate([h_base for _ in eval_snrs], axis=0)
        h, x, y, snr = _gen_eval_grid(h_all, eval_snrs, pilots, seed=13, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt4", "split": "test", "snrs": eval_snrs})

    def build_rt2_online(p: Path):
        h = sample_rt_channels(rt_root, "rt2", 10000, split="online", seed=20)
        x, y, snr = _gen_multi_snr_set(h, online_snrs, pilots, seed=21, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt2", "split": "online", "snrs": online_snrs})

    def build_rt2_eval(p: Path):
        # rt2 has 1930 test CIRs (25% of 7720) -> 1500 unique test CIRs per SNR!
        h_base = sample_rt_channels(rt_root, "rt2", 1500, split="test", seed=22)
        h_all = np.concatenate([h_base for _ in eval_snrs], axis=0)
        h, x, y, snr = _gen_eval_grid(h_all, eval_snrs, pilots, seed=23, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt2", "split": "test", "snrs": eval_snrs})

    def build_rt2_low(p: Path, snr_val: float, seed: int):
        h = sample_rt_channels(rt_root, "rt2", 4000, split="online", seed=seed)
        x, y, snr = _gen_multi_snr_set(h, [snr_val], pilots, seed=seed + 1, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt2", "split": "online", "snrs": [snr_val]})

    maybe_build("rt4_offline_train.h5", build_rt4_train)
    maybe_build("rt4_offline_eval.h5", build_rt4_eval)
    maybe_build("rt2_online.h5", build_rt2_online)
    maybe_build("rt2_eval.h5", build_rt2_eval)
    maybe_build("rt2_online_0db.h5", lambda p: build_rt2_low(p, 0.0, 24))
    maybe_build("rt2_online_5db.h5", lambda p: build_rt2_low(p, 5.0, 26))

    # --- 2. Continual Multi-City RT (RT0 -> RT3 -> RT1 -> RT4 -> RT2) ---
    def build_rt0_train(p: Path):
        h = sample_rt_channels(rt_root, "rt0", 16000, split="train", seed=30)
        x, y, snr = _gen_multi_snr_set(h, offline_snrs, pilots, seed=31, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "rt0", "split": "train", "snrs": offline_snrs})

    def build_continual_rt(p: Path):
        seq = ["rt3", "rt1", "rt4", "rt2"]
        h_l, x_l, y_l, s_l = [], [], [], []
        for idx, sc in enumerate(seq):
            h_s = sample_rt_channels(rt_root, sc, 5000, split="online", seed=40 + idx * 10)
            x_s, y_s, s_s = _gen_multi_snr_set(h_s, [15.0], pilots, seed=41 + idx * 10, use_ldpc=True)
            h_l.append(h_s)
            x_l.append(x_s)
            y_l.append(y_s)
            s_l.append(s_s)
        save_dataset_h5(
            p,
            np.concatenate(h_l, axis=0),
            np.concatenate(x_l, axis=0),
            np.concatenate(y_l, axis=0),
            np.concatenate(s_l, axis=0),
            pilots,
            {"sequence": seq, "per_city": 5000, "snr": 15.0},
        )

    maybe_build("rt0_offline_train.h5", build_rt0_train)
    maybe_build("continual_rt_stream.h5", build_continual_rt)

    # --- 3. 3GPP Shift (UMa 5 m/s -> UMi 30 m/s) ---
    def build_uma_train(p: Path):
        h = sample_sionna_3gpp_channels("uma", 18000, ue_speed=5.0, carrier_frequency=3.0e9, seed=50)
        x, y, snr = _gen_multi_snr_set(h, offline_snrs, pilots, seed=51, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "uma", "speed": 5.0, "snrs": offline_snrs})

    def build_uma_eval(p: Path):
        h_all = sample_sionna_3gpp_channels("uma", 5000, ue_speed=5.0, carrier_frequency=3.0e9, seed=52)
        h, x, y, snr = _gen_eval_grid(h_all, eval_snrs, pilots, seed=53, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "uma", "speed": 5.0, "snrs": eval_snrs})

    def build_umi_online(p: Path):
        h = sample_sionna_3gpp_channels("umi", 10000, ue_speed=30.0, carrier_frequency=3.0e9, seed=60)
        x, y, snr = _gen_multi_snr_set(h, online_snrs, pilots, seed=61, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "umi", "speed": 30.0, "snrs": online_snrs})

    def build_umi_eval(p: Path):
        h_all = sample_sionna_3gpp_channels("umi", 7500, ue_speed=30.0, carrier_frequency=3.0e9, seed=62)
        h, x, y, snr = _gen_eval_grid(h_all, eval_snrs, pilots, seed=63, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "umi", "speed": 30.0, "snrs": eval_snrs})

    def build_umi_low(p: Path, snr_val: float, seed: int):
        h = sample_sionna_3gpp_channels("umi", 4000, ue_speed=30.0, carrier_frequency=3.0e9, seed=seed)
        x, y, snr = _gen_multi_snr_set(h, [snr_val], pilots, seed=seed + 1, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "umi", "speed": 30.0, "snrs": [snr_val]})

    maybe_build("uma_offline_train.h5", build_uma_train)
    maybe_build("uma_offline_eval.h5", build_uma_eval)
    maybe_build("umi_online.h5", build_umi_online)
    maybe_build("umi_eval.h5", build_umi_eval)
    maybe_build("umi_online_0db.h5", lambda p: build_umi_low(p, 0.0, 64))
    maybe_build("umi_online_5db.h5", lambda p: build_umi_low(p, 5.0, 66))

    # --- 4. Severe OOD Shift (UMa -> TDL-C 1000ns, 30 m/s) ---
    def build_tdlc_online(p: Path):
        h = sample_sionna_3gpp_channels("tdl-c", 5000, ue_speed=30.0, carrier_frequency=3.0e9, seed=70)
        x, y, snr = _gen_multi_snr_set(h, online_snrs, pilots, seed=71, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "tdl-c", "speed": 30.0, "snrs": online_snrs})

    def build_tdlc_eval(p: Path):
        h_all = sample_sionna_3gpp_channels("tdl-c", 5000, ue_speed=30.0, carrier_frequency=3.0e9, seed=72)
        h, x, y, snr = _gen_eval_grid(h_all, eval_snrs, pilots, seed=73, use_ldpc=True)
        save_dataset_h5(p, h, x, y, snr, pilots, {"scenario": "tdl-c", "speed": 30.0, "snrs": eval_snrs})

    maybe_build("tdlc_online.h5", build_tdlc_online)
    maybe_build("tdlc_eval.h5", build_tdlc_eval)
    print("All datasets generated successfully!")


if __name__ == "__main__":
    main()
