"""F3.2 Preparation: Strictly Disjoint Final Test Sets + 3 Truly Independent Online Streams & Offline Inits.

Guarantees 100% zero leakage & true multi-repeat independence:
  1. RT2 CIR Audit & Zero-Overlap Partition:
     Identifies the exact 341 RT2 CIRs NEVER touched by ANY previous dataset
     (rt2_online*, rt2_eval*, rt2_eval_indep). Uses ONLY those 341 strictly untouched CIRs
     for `rt2_f3_final_test.h5` (341 CIRs x 5 SNRs = 1,705 LDPC-coded frames, 0 overlap!).
     Draws 3 independent online streams (`rt2_f3_online_rep{0,1,2}.h5`, 10k TTIs each)
     and 3 independent 5 dB streams (`rt2_f3_online_5db_rep{0,1,2}.h5`, 4k TTIs each)
     strictly from the remaining non-test, non-dev online CIR pool!
  2. 3GPP UMi (30 m/s) Fresh Unseen Seeds:
     Generates 3 brand-new independent online streams (`umi_f3_online_rep{0,1,2}.h5`),
     3 brand-new 5 dB online streams (`umi_f3_online_5db_rep{0,1,2}.h5`), and
     1 brand-new unseen final LDPC test set (`umi_f3_final_test.h5`, 1,000/SNR x 5 = 5,000 frames).
  3. 3 Truly Independent Offline Model Initializations (`rep = 0, 1, 2`, seeds = 101, 202, 303):
     Independently pretrains UnifiedDDNetV2 (T1) and FullFrameNeuralEMNet (T2) from fresh
     random weight initializations on `uma_offline_train.h5` and `rt4_offline_train.h5`.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path
from typing import Set

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import h5py
import numpy as np
import torch

from channel_adapt.data_gen import (
    _cir_to_ofdm_channel_np,
    apply_awgn_np,
    generate_ldpc_qpsk_frames,
    load_dataset_h5,
    sample_sionna_3gpp_channels,
)
from channel_adapt.round2_models import (
    FullFrameNeuralEMNet,
    UnifiedDDNetV2,
    pretrain_unified_v2_and_neural_em,
)


def save_h5(path: Path, **arrays):
    with h5py.File(path, "w") as hf:
        for k, v in arrays.items():
            hf.create_dataset(k, data=v)


def generate_disjoint_rt2_datasets(data_dir: Path, rt_root: Path):
    """Build strictly untouched final test set + 3 independent online streams from disjoint RT2 CIRs."""
    final_test_path = data_dir / "rt2_f3_final_test.h5"
    if final_test_path.exists() and (data_dir / "rt2_f3_online_5db_rep2.h5").exists():
        print("  [RT2 F3] Cached disjoint RT2 datasets already exist, skipping.")
        return

    t0 = time.perf_counter()
    with open(rt_root / "rt2" / "a.pkl", "rb") as f:
        a = np.asarray(pickle.load(f), dtype=np.complex64)
    with open(rt_root / "rt2" / "tau.pkl", "rb") as f:
        tau = np.asarray(pickle.load(f), dtype=np.float32)

    n_rt2 = a.shape[0]
    h_all = _cir_to_ofdm_channel_np(a, tau)  # [7720, 14, 72]
    # Fingerprint every CIR cleanly to guarantee zero overlap with ALL prior RT2 datasets
    fp_to_indices = {}
    for i in range(n_rt2):
        k = tuple(np.round(h_all[i, 0, :4].view(np.float32), 5))
        fp_to_indices.setdefault(k, []).append(i)

    prior_used: Set[int] = set()
    for fn in [
        "rt2_eval.h5", "rt2_eval_indep.h5", "rt2_online.h5",
        "rt2_online_0db.h5", "rt2_online_5db.h5", "continual_rt_stream.h5",
    ]:
        p = data_dir / fn
        if not p.exists():
            continue
        with h5py.File(p, "r") as hf:
            hs = hf["h"][:]
        for j in range(hs.shape[0]):
            k = tuple(np.round(hs[j, 0, :4].view(np.float32), 5))
            if k in fp_to_indices:
                prior_used.update(fp_to_indices[k])

    untouched_idx = sorted(set(range(n_rt2)) - prior_used)
    # Online pool strictly excludes untouched_idx AND previous dev test pool perm[:1930]
    perm = np.random.default_rng(2026).permutation(n_rt2)
    dev_pool = set(perm[:1930].tolist())
    untouched_set = set(untouched_idx)
    online_pool = np.array(sorted(set(range(n_rt2)) - dev_pool - untouched_set), dtype=np.int64)

    assert len(set(online_pool.tolist()) & untouched_set) == 0, "LEAKAGE DETECTED!"
    assert len(set(online_pool.tolist()) & dev_pool) == 0, "LEAKAGE DETECTED!"
    print(
        f"  [RT2 F3 CIR Audit] total={n_rt2}, strictly_untouched_final_test={len(untouched_idx)}, "
        f"disjoint_online_pool={len(online_pool)}, overlap=0"
    )

    ref = load_dataset_h5(data_dir / "rt4_offline_train.h5")
    pilots = ref["pilots"]

    # 1. Final strictly untouched RT2 LDPC-coded test set (all untouched CIRs x 5 SNRs)
    h_test_base = h_all[untouched_idx]
    n_c = len(untouched_idx)
    snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
    hl, xl, yl, sl, bl = [], [], [], [], []
    for idx_s, snr in enumerate(snrs):
        sa = np.full((n_c,), float(snr), dtype=np.float32)
        xs, info_b = generate_ldpc_qpsk_frames(n_c, pilots, seed=6900 + idx_s * 19, use_ldpc=True)
        ys = apply_awgn_np(h_test_base, xs, sa, seed=6950 + idx_s * 19)
        hl.append(h_test_base); xl.append(xs); yl.append(ys); sl.append(sa); bl.append(info_b.astype(np.uint8))
    save_h5(
        final_test_path,
        h=np.concatenate(hl, 0), x=np.concatenate(xl, 0), y=np.concatenate(yl, 0),
        snr_db=np.concatenate(sl, 0), info_bits=np.concatenate(bl, 0), pilots=pilots,
        cir_indices=np.array(untouched_idx, dtype=np.int64),
    )

    # 2. 3 independent online streams (10k TTIs @ 10-15 dB) + 3 independent 5 dB streams (4k TTIs)
    for rep in range(3):
        seed_base = 6100 + rep * 100
        rng = np.random.default_rng(seed_base)
        # Normal 10-15 dB stream
        pick = online_pool[rng.integers(0, len(online_pool), size=10000)]
        h_on = h_all[pick]
        s_on = rng.choice(np.array([10.0, 15.0], dtype=np.float32), size=10000)
        x_on, _ = generate_ldpc_qpsk_frames(10000, pilots, seed=seed_base + 11, use_ldpc=False)
        y_on = apply_awgn_np(h_on, x_on, s_on, seed=seed_base + 22)
        save_h5(data_dir / f"rt2_f3_online_rep{rep}.h5", h=h_on, x=x_on, y=y_on, snr_db=s_on, pilots=pilots)

        # 5 dB stream
        pick5 = online_pool[rng.integers(0, len(online_pool), size=4000)]
        h_on5 = h_all[pick5]
        s_on5 = np.full((4000,), 5.0, dtype=np.float32)
        x_on5, _ = generate_ldpc_qpsk_frames(4000, pilots, seed=seed_base + 33, use_ldpc=False)
        y_on5 = apply_awgn_np(h_on5, x_on5, s_on5, seed=seed_base + 44)
        save_h5(data_dir / f"rt2_f3_online_5db_rep{rep}.h5", h=h_on5, x=x_on5, y=y_on5, snr_db=s_on5, pilots=pilots)
    print(f"  [RT2 F3] Generated disjoint test + 3 independent online streams in {time.perf_counter()-t0:.1f}s")


def generate_disjoint_umi_datasets(data_dir: Path):
    """Build fresh unseen Sionna 3GPP UMi (30 m/s) final test + 3 independent online streams."""
    final_test_path = data_dir / "umi_f3_final_test.h5"
    if final_test_path.exists() and (data_dir / "umi_f3_online_5db_rep2.h5").exists():
        print("  [UMi F3] Cached independent UMi datasets already exist, skipping.")
        return

    t0 = time.perf_counter()
    ref = load_dataset_h5(data_dir / "uma_offline_train.h5")
    pilots = ref["pilots"]

    # 1. Final brand-new unseen LDPC-coded test set (1,000/SNR x 5 = 5,000 frames, seed 5999)
    snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
    n_each = 1000
    h_test = sample_sionna_3gpp_channels("umi", n_each * len(snrs), ue_speed=30.0, seed=5999)
    hl, xl, yl, sl, bl = [], [], [], [], []
    for idx_s, snr in enumerate(snrs):
        hs = h_test[idx_s * n_each : (idx_s + 1) * n_each]
        sa = np.full((n_each,), float(snr), dtype=np.float32)
        xs, info_b = generate_ldpc_qpsk_frames(n_each, pilots, seed=5900 + idx_s * 17, use_ldpc=True)
        ys = apply_awgn_np(hs, xs, sa, seed=5950 + idx_s * 17)
        hl.append(hs); xl.append(xs); yl.append(ys); sl.append(sa); bl.append(info_b.astype(np.uint8))
    save_h5(
        final_test_path,
        h=np.concatenate(hl, 0), x=np.concatenate(xl, 0), y=np.concatenate(yl, 0),
        snr_db=np.concatenate(sl, 0), info_bits=np.concatenate(bl, 0), pilots=pilots,
    )

    # 2. 3 brand-new independent online streams (10k @ 10-15 dB) + 3 independent 5 dB streams (4k)
    for rep in range(3):
        seed_base = 5100 + rep * 100
        rng = np.random.default_rng(seed_base)
        h_on = sample_sionna_3gpp_channels("umi", 10000, ue_speed=30.0, seed=seed_base + 1)
        s_on = rng.choice(np.array([10.0, 15.0], dtype=np.float32), size=10000)
        x_on, _ = generate_ldpc_qpsk_frames(10000, pilots, seed=seed_base + 11, use_ldpc=False)
        y_on = apply_awgn_np(h_on, x_on, s_on, seed=seed_base + 22)
        save_h5(data_dir / f"umi_f3_online_rep{rep}.h5", h=h_on, x=x_on, y=y_on, snr_db=s_on, pilots=pilots)

        h_on5 = sample_sionna_3gpp_channels("umi", 4000, ue_speed=30.0, seed=seed_base + 2)
        s_on5 = np.full((4000,), 5.0, dtype=np.float32)
        x_on5, _ = generate_ldpc_qpsk_frames(4000, pilots, seed=seed_base + 33, use_ldpc=False)
        y_on5 = apply_awgn_np(h_on5, x_on5, s_on5, seed=seed_base + 44)
        save_h5(data_dir / f"umi_f3_online_5db_rep{rep}.h5", h=h_on5, x=x_on5, y=y_on5, snr_db=s_on5, pilots=pilots)
    print(f"  [UMi F3] Generated unseen test + 3 independent online streams in {time.perf_counter()-t0:.1f}s")


def pretrain_three_inits(base_name: str, data_dir: Path, ckpt_dir: Path, device: str):
    """Pretrain 3 truly independent offline initializations (seeds 101, 202, 303) for T1 and T2."""
    tr_f = "rt4_offline_train.h5" if base_name == "rt4_to_rt2" else "uma_offline_train.h5"
    va_f = "rt4_offline_eval.h5" if base_name == "rt4_to_rt2" else "uma_offline_eval.h5"
    tr = load_dataset_h5(data_dir / tr_f)
    va = load_dataset_h5(data_dir / va_f)
    pilots = torch.from_numpy(tr["pilots"])

    seeds = [101, 202, 303]
    for rep, sd in enumerate(seeds):
        p_t1 = ckpt_dir / f"udd_v2_{base_name}_init{rep}.pt"
        p_t2 = ckpt_dir / f"neural_em_{base_name}_init{rep}.pt"
        if p_t1.exists() and p_t2.exists():
            print(f"  [Init {base_name} rep={rep}] Checkpoints exist, skipping.")
            continue
        print(f"\n  >>> Pretraining independent offline init {base_name} rep={rep} (seed={sd})...")
        torch.manual_seed(sd)
        np.random.seed(sd)
        t1 = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
        t2 = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
        pretrain_unified_v2_and_neural_em(
            t1, t2,
            torch.from_numpy(tr["h"]), torch.from_numpy(tr["y"]),
            torch.from_numpy(tr["x"]), torch.from_numpy(tr["snr_db"]),
            pilots,
            torch.from_numpy(va["h"]), torch.from_numpy(va["y"]),
            torch.from_numpy(va["snr_db"]),
            epochs_t1=60, epochs_t2=35, batch_size=128, device=device,
        )
        torch.save(t1.state_dict(), p_t1)
        torch.save(t2.state_dict(), p_t2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="all", choices=["all", "data", "init_rt", "init_uma"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--rt-root", type=str, default="third_party/ChannelMAE/ray_tracing_data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, cd = Path(args.data_dir), Path(args.ckpt_dir)
    cd.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "data"):
        generate_disjoint_rt2_datasets(dd, Path(args.rt_root))
        generate_disjoint_umi_datasets(dd)
    if args.stage in ("all", "init_rt"):
        pretrain_three_inits("rt4_to_rt2", dd, cd, args.device)
    if args.stage in ("all", "init_uma"):
        pretrain_three_inits("uma_to_umi", dd, cd, args.device)
    print("\nFinished final_01 preparation cleanly!")


if __name__ == "__main__":
    main()
