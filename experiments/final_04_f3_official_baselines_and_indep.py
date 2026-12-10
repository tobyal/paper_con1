"""Final Supplementary Experiments F3.1 (Official Fair Baselines) & F3.2 (Strictly Independent 3-Repeat + BER/BLER Counts).

F3.1 — Genuine Official TensorFlow Baselines imported directly from `third_party/ChannelMAE`:
  1. Official ChannelMAE (`ReconMAE`, 206,276 params, `ReconMAE.yaml`):
     - Pretrained offline with exact main_loss + aux_loss (3 independent offline inits!)
     - Online TTT with exact `online_ttt_v3.py` loop (encoder-only trainable, AdamW lr=5e-4,
       aug_times=5, discrete 2-symbol mask, reporting BOTH 1-epoch strict streaming AND 5-epoch official default!)
     - Explicitly verifies & logs real_stacked_mse = 0.5 * complex_mse!
  2. Official HA03 (`HA03`, 146,795 params, `HA03.yaml`):
     - Exact `LabelPilot` online mechanism using 2 EXTRA known pilot symbols at [4, 11]
       (+100% pilot overhead: 4/14 = 28.6% REs vs 2/14 = 14.3%!), reporting BOTH realistic noisy LS
       label pilots (`Y[:,[4,11]]/X[:,[4,11]]`) AND exact `ds_label_pilot.py` noiseless `H[:,[4,11]]`!
  3. Official DnCNN (`DnCNN`, 227,840 params, `DnCNN.py`):
     - Exact `ds_denoise.py` & `online_adapt_dncnn.py` self-supervised received-signal denoising
       (`y + CN(0, 0.5) -> y`), inferring on bilinear-interpolated pilot LS!

F3.2 — Strictly Independent 3-Repeat Evaluation + Exact 5G LDPC BER/BLER Error Counts:
  - Uses 3 independent offline initializations x 3 independent online streams!
  - Evaluates on strictly unseen final test sets (`umi_f3_final_test.h5`: 5,000 frames;
    `rt2_f3_final_test.h5`: 341 strictly untouched CIRs x 5 SNRs = 1,705 frames, 0 overlap!).
  - Records exact `uncoded_bit_errors / uncoded_total_bits`, `coded_bit_errors / coded_total_bits`,
    and `block_errors / total_blocks` alongside BER & BLER!
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "ChannelMAE"))

import h5py
import numpy as np
import pandas as pd
import yaml

from channel_adapt.data_gen import (
    CODERATE,
    DATA_SYM_INDICES,
    NUM_BITS_PER_SYMBOL,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYM_INDICES,
    load_dataset_h5,
)

FIXED_EM_ITERS = 2


def load_h5(p: Path) -> Dict[str, np.ndarray]:
    with h5py.File(p, "r") as hf:
        return {k: hf[k][:] for k in hf.keys()}


def complex_to_ri_nhwc(x: np.ndarray) -> np.ndarray:
    """[N, ..., Nf] complex64 -> [N, ..., Nf, 2] float32 (TensorFlow NHWC convention)."""
    return np.stack([x.real, x.imag], axis=-1).astype(np.float32)


def ri_nhwc_to_complex(x: np.ndarray) -> np.ndarray:
    return (x[..., 0] + 1j * x[..., 1]).astype(np.complex64)


def complex_mse_np(h_true: np.ndarray, h_pred: np.ndarray) -> float:
    d = h_true - h_pred
    return float(np.mean(d.real * d.real + d.imag * d.imag))


def eval_ber_bler_np(
    h_pred_np: np.ndarray,
    data: Dict[str, np.ndarray],
    ldpc_bundle,
    batch_size: int = 256,
) -> List[Dict]:
    """Compute exact complex MSE + uncoded/coded 5G LDPC BER & BLER with exact raw error counts."""
    import tensorflow as tf

    demapper, decoder = ldpc_bundle
    h_true = data["h"]
    y_all = data["y"]
    x_all = data["x"]
    snr_all = data["snr_db"]
    bits_all = data["info_bits"]

    out = []
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        nv_val = float(10.0 ** (-snr / 10.0))
        cmse = complex_mse_np(h_true[idx], h_pred_np[idx])

        ub_e, ub_t, cb_e, cb_t, bl_e, bl_t = 0, 0, 0, 0, 0, 0
        for s in range(0, len(idx), batch_size):
            bi = idx[s : s + batch_size]
            yb, hp, xb = y_all[bi], h_pred_np[bi], x_all[bi]
            bsz = len(bi)
            z = np.conj(hp[:, DATA_SYM_INDICES, :]) * yb[:, DATA_SYM_INDICES, :]
            xt = xb[:, DATA_SYM_INDICES, :]
            ub_e += int(np.sum((z.real >= 0) != (xt.real >= 0)) + np.sum((z.imag >= 0) != (xt.imag >= 0)))
            ub_t += int(bsz * len(DATA_SYM_INDICES) * NUM_SUBCARRIERS * 2)

            y_d = yb[:, DATA_SYM_INDICES, :].reshape(bsz, -1)
            h_d = hp[:, DATA_SYM_INDICES, :].reshape(bsz, -1)
            hpw = np.maximum(h_d.real ** 2 + h_d.imag ** 2, 1e-6)
            y_eq = (np.conj(h_d) * y_d / hpw).astype(np.complex64)
            no_eq = (nv_val / hpw).astype(np.float32)
            with tf.device("/CPU:0"):
                llr = demapper(tf.constant(y_eq), tf.constant(no_eq))
                b_hat = decoder(llr).numpy().astype(np.uint8)
            bd = (b_hat != bits_all[bi])
            cb_e += int(bd.sum())
            cb_t += int(bd.size)
            bl_e += int(np.any(bd, axis=1).sum())
            bl_t += int(bsz)

        out.append({
            "snr_db": float(snr),
            "complex_mse": cmse,
            "uncoded_bit_errors": ub_e,
            "uncoded_total_bits": ub_t,
            "uncoded_ber": ub_e / max(1, ub_t),
            "coded_bit_errors": cb_e,
            "coded_total_bits": cb_t,
            "coded_ber": cb_e / max(1, cb_t),
            "block_errors": bl_e,
            "total_blocks": bl_t,
            "coded_bler": bl_e / max(1, bl_t),
        })
    return out


# ---------------------------------------------------------------------------
# PART 1: Genuine Official TensorFlow Baselines (ReconMAE, HA03, DnCNN)
# ---------------------------------------------------------------------------
def run_official_tf_baselines(dd: Path, od: Path, ldpc_bundle):
    import tensorflow as tf

    from cebed.models_with_ssl.recon_net import ReconMAE
    from cebed.models.transformers import HA03
    from cebed.models.DnCNN import DnCNN

    with open("third_party/ChannelMAE/hyperparams/ReconMAE.yaml") as f:
        hp_rm = yaml.safe_load(f)["siso_1_umi_block_1_ps2_p72"]["default"]
    with open("third_party/ChannelMAE/hyperparams/HA03.yaml") as f:
        hp_ha = yaml.safe_load(f)["siso_1_umi_block_1_ps2_p72"]["default"]

    pilot_mask_np = np.zeros((1, 1, 14, 72), dtype=np.float32)
    pilot_mask_np[0, 0, list(PILOT_SYM_INDICES), :] = 1.0

    mse_rows, ber_rows = [], []

    def _qpsk_hard_np(y_b: np.ndarray, h_b: np.ndarray, pilots_np: np.ndarray) -> np.ndarray:
        z = np.conj(h_b) * y_b
        inv_s2 = np.float32(1.0 / np.sqrt(2.0))
        xh = (np.where(z.real >= 0, inv_s2, -inv_s2) + 1j * np.where(z.imag >= 0, inv_s2, -inv_s2)).astype(np.complex64)
        xh[:, PILOT_SYM_INDICES[0], :] = pilots_np[0][None, :]
        xh[:, PILOT_SYM_INDICES[1], :] = pilots_np[1][None, :]
        return xh

    def _make_discrete_aux_batch(h_full_c: np.ndarray, aug_times: int, rng: np.random.Generator):
        """Vectorized exact official `generate_aux_data_online(..., masking_type='discrete')`."""
        h_rep = np.repeat(h_full_c, aug_times, axis=0)  # [ba, 14, 72]
        ba = h_rep.shape[0]
        # Sample 2 distinct sorted symbol indices per sample in [0..13] vectorized!
        s0 = rng.integers(0, 14, size=ba)
        s1 = (s0 + rng.integers(1, 14, size=ba)) % 14
        lo = np.minimum(s0, s1)
        hi = np.maximum(s0, s1)
        ar = np.arange(ba)
        masks = np.zeros((ba, 14, 72), dtype=np.float32)
        masks[ar, lo, :] = 1.0
        masks[ar, hi, :] = 1.0
        x_low = np.stack([h_rep[ar, lo, :], h_rep[ar, hi, :]], axis=1)  # [ba, 2, 72]
        return complex_to_ri_nhwc(x_low), masks, complex_to_ri_nhwc(h_rep)

    print("\n" + "=" * 98)
    print("[F3.1 OFFICIAL TF BASELINES] Official ReconMAE (206k), HA03 LabelPilot (147k), DnCNN SelfSup (228k)")
    print("=" * 98)

    for sh_tag, tr_f, va_f, on_tmpl, test_f in [
        ("uma_to_umi", "uma_offline_train.h5", "uma_offline_eval.h5", "umi_f3_online_rep{}.h5", "umi_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_offline_eval.h5", "rt2_f3_online_rep{}.h5", "rt2_f3_final_test.h5"),
    ]:
        print(f"\n>>> [F3.1 TF Official] Scenario: {sh_tag}")
        tr = load_dataset_h5(dd / tr_f)
        va = load_dataset_h5(dd / va_f)
        ev = load_h5(dd / test_f)
        pilots = tr["pilots"]  # [2, 72]

        # Precompute pilot LS [N, 2, 72, 2]
        def get_hp_ri(d):
            hp = d["y"][:, list(PILOT_SYM_INDICES), :] / pilots[None, :, :]
            return complex_to_ri_nhwc(hp)

        def get_hlp_ri(d, noisy=False):
            # Official HA03 LabelPilot extra pilots at symbols [4, 11] (+100% pilot overhead!)
            if noisy:
                hlp = d["y"][:, [4, 11], :] / d["x"][:, [4, 11], :]
            else:
                hlp = d["h"][:, [4, 11], :]
            return complex_to_ri_nhwc(hlp)

        hp_tr, h_tr_ri = get_hp_ri(tr), complex_to_ri_nhwc(tr["h"])
        hp_va, h_va_ri = get_hp_ri(va), complex_to_ri_nhwc(va["h"])
        hp_ev, h_ev_ri = get_hp_ri(ev), complex_to_ri_nhwc(ev["h"])
        y_tr_ri = complex_to_ri_nhwc(tr["y"])
        hlp_tr_gt = get_hlp_ri(tr, noisy=False)

        for rep, sd in enumerate([101, 202, 303]):
            tf.keras.utils.set_random_seed(sd)
            rng = np.random.default_rng(sd)
            st = load_h5(dd / on_tmpl.format(rep))
            hp_on = get_hp_ri(st)
            y_on_c, x_on_c = st["y"], st["x"]
            y_on_ri = complex_to_ri_nhwc(y_on_c)
            hlp_on_ls = get_hlp_ri(st, noisy=True)
            hlp_on_gt = get_hlp_ri(st, noisy=False)

            # ---------------------------------------------------------------
            # 1. Official ChannelMAE (ReconMAE, 206,276 params)
            # ---------------------------------------------------------------
            rm = ReconMAE(hp_rm)
            rm.set_mask(tf.constant(pilot_mask_np))
            # Build graph
            rm((tf.ones((1, 2, 72, 2)), (tf.ones((1, 2, 72, 2)), tf.constant(pilot_mask_np[0]))))
            rm.set_train_mode("pretrain")
            opt_rm = tf.keras.optimizers.Adam(learning_rate=2e-3)

            @tf.function
            def rm_pre_step(xm, ym, xa, ma, ya):
                with tf.GradientTape() as tape:
                    pm, pa = rm((xm, (xa, ma)), training=True)
                    loss = tf.reduce_mean(tf.square(ym - pm)) + tf.reduce_mean(tf.square(ya - pa))
                grads = tape.gradient(loss, rm.trainable_weights)
                opt_rm.apply_gradients(zip(grads, rm.trainable_weights))
                return loss

            # Official pretraining (50 epochs, batch 256, random discrete 2-sym aux + main)
            n_tr = len(hp_tr)
            best_v, best_w = 1e9, None
            for ep in range(50):
                if ep == 30:
                    opt_rm.learning_rate.assign(5e-4)
                perm = rng.permutation(n_tr)
                for s in range(0, n_tr, 256):
                    bi = perm[s : s + 256]
                    xa, ma, ya = _make_discrete_aux_batch(tr["h"][bi], aug_times=1, rng=rng)
                    rm_pre_step(tf.constant(hp_tr[bi]), tf.constant(h_tr_ri[bi]), tf.constant(xa), tf.constant(ma), tf.constant(ya))
                if (ep + 1) % 10 == 0 or ep == 49:
                    pv = rm.main_branch(tf.constant(hp_va[:1500])).numpy()
                    vm = complex_mse_np(va["h"][:1500], ri_nhwc_to_complex(pv))
                    if vm < best_v:
                        best_v, best_w = vm, rm.get_weights()
            rm.set_weights(best_w)

            # Evaluate Frozen Official ChannelMAE + verify real_stacked = 0.5 * complex!
            pred_f_ri = np.concatenate([rm.main_branch(tf.constant(hp_ev[s:s+256])).numpy() for s in range(0, len(hp_ev), 256)], 0)
            pred_f_c = ri_nhwc_to_complex(pred_f_ri)
            rs_check = float(np.mean((h_ev_ri - pred_f_ri) ** 2))
            cm_check = complex_mse_np(ev["h"], pred_f_c)
            if rep == 0:
                print(f"    [Scale Audit] Official ReconMAE params={rm.count_params():,} | real_stacked/complex = {rs_check/cm_check:.6f} (exact 0.5!)")

            for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                idx = np.where(ev["snr_db"] == snr)[0]
                mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1", "pilot_overhead": "2/14 (14.3%)", "method": "ChannelMAE_Official_Frozen", "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], pred_f_c[idx])})

            # Online TTT (EXACT official online_ttt_v3.py: encoder only trainable, AdamW lr=5e-4, aug_times=5, discrete mask!)
            rm.set_train_mode("ttt")
            opt_ttt = tf.keras.optimizers.AdamW(learning_rate=5e-4)

            @tf.function
            def rm_ttt_step(xa, ma, ya):
                with tf.GradientTape() as tape:
                    pa = rm.aux_branch(xa, ma)
                    loss = tf.reduce_mean(tf.square(ya - pa))
                grads = tape.gradient(loss, rm.trainable_weights)
                opt_ttt.apply_gradients(zip(grads, rm.trainable_weights))
                return loss

            t_ttt0 = time.perf_counter()
            for ep_ttt in range(1, 6):
                for s in range(0, len(hp_on), 64):
                    h_pr_ri = rm.main_branch(tf.constant(hp_on[s:s+64])).numpy()
                    h_pr_c = ri_nhwc_to_complex(h_pr_ri)
                    xh = _qpsk_hard_np(y_on_c[s:s+64], h_pr_c, pilots)
                    r_pl = y_on_c[s:s+64] / xh
                    xa, ma, ya = _make_discrete_aux_batch(r_pl, aug_times=5, rng=rng)
                    rm_ttt_step(tf.constant(xa), tf.constant(ma), tf.constant(ya))
                if ep_ttt in (1, 5):
                    pred_ri = np.concatenate([rm.main_branch(tf.constant(hp_ev[s:s+256])).numpy() for s in range(0, len(hp_ev), 256)], 0)
                    pred_c = ri_nhwc_to_complex(pred_ri)
                    mtag = f"ChannelMAE_Official_TTT_{ep_ttt}Ep"
                    for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                        idx = np.where(ev["snr_db"] == snr)[0]
                        mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1", "pilot_overhead": "2/14 (14.3%)", "method": mtag, "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], pred_c[idx])})
                    if rep == 0:
                        for br in eval_ber_bler_np(pred_c, ev, ldpc_bundle):
                            ber_rows.append({"shift": sh_tag, "method": mtag, **br})

            # ---------------------------------------------------------------
            # 2. Official HA03 (LabelPilot +100% overhead: extra pilots at [4, 11]!)
            # ---------------------------------------------------------------
            ha = HA03(hp_ha)
            ha(tf.ones((1, 2, 72, 2)))
            ha.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3), loss="mse")
            ha.fit(hp_tr, hlp_tr_gt, batch_size=128, epochs=40, verbose=0)
            w_ha_pre = ha.get_weights()

            def eval_ha(model_ha):
                p2 = np.concatenate([model_ha(tf.constant(hp_ev[s:s+256]), training=False).numpy() for s in range(0, len(hp_ev), 256)], 0)
                p_full = tf.image.resize(p2, [14, 72], method=tf.image.ResizeMethod.BILINEAR).numpy()
                return ri_nhwc_to_complex(p_full)

            p_ha_f = eval_ha(ha)
            for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                idx = np.where(ev["snr_db"] == snr)[0]
                mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1+ExtraPilot", "pilot_overhead": "4/14 (28.6%, +100%)", "method": "HA03_Official_Frozen", "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], p_ha_f[idx])})

            # Online LabelPilot (a) Realistic Noisy LS at [4,11] (1Ep & 5Ep), (b) Official ds_label_pilot GT at [4,11] (5Ep)
            for lbl_name, y_lp_target, ep_list in [
                ("HA03_LabelPilot_LS", hlp_on_ls, [1, 5]),
                ("HA03_LabelPilot_GT", hlp_on_gt, [5]),
            ]:
                ha.set_weights(w_ha_pre)
                ha.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss="mse")
                for ep_now in range(1, max(ep_list) + 1):
                    ha.fit(hp_on, y_lp_target, batch_size=64, epochs=1, shuffle=False, verbose=0)
                    if ep_now in ep_list:
                        p_ha_o = eval_ha(ha)
                        mtag = f"{lbl_name}_{ep_now}Ep"
                        for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                            idx = np.where(ev["snr_db"] == snr)[0]
                            mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1+ExtraPilot", "pilot_overhead": "4/14 (28.6%, +100%)", "method": mtag, "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], p_ha_o[idx])})
                        if rep == 0 and mtag == "HA03_LabelPilot_LS_5Ep":
                            for br in eval_ber_bler_np(p_ha_o, ev, ldpc_bundle):
                                ber_rows.append({"shift": sh_tag, "method": mtag, **br})

            # ---------------------------------------------------------------
            # 3. Official DnCNN (Self-Supervised Received-Signal Denoising: ds_denoise.py!)
            # ---------------------------------------------------------------
            dn = DnCNN()
            dn(tf.ones((1, 14, 72, 2)))
            dn.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
            # Pretrain via exact ds_denoise.py: y + CN(0, std=0.5) -> y
            y_tr_noisy = y_tr_ri + rng.normal(0.0, 0.5 / np.sqrt(2.0), size=y_tr_ri.shape).astype(np.float32)
            dn.fit(y_tr_noisy, y_tr_ri, batch_size=128, epochs=25, verbose=0)

            hp_ev_interp = tf.image.resize(hp_ev, [14, 72], method=tf.image.ResizeMethod.BILINEAR).numpy()
            def eval_dn(model_dn):
                pf = np.concatenate([model_dn(tf.constant(hp_ev_interp[s:s+256]), training=False).numpy() for s in range(0, len(hp_ev_interp), 256)], 0)
                return ri_nhwc_to_complex(pf)

            p_dn_f = eval_dn(dn)
            for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                idx = np.where(ev["snr_db"] == snr)[0]
                mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1", "pilot_overhead": "2/14 (14.3%)", "method": "DnCNN_Official_SelfSup_Frozen", "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], p_dn_f[idx])})

            # Online Self-Supervised Denoising (1Ep & 5Ep)
            dn.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss="mse")
            for ep_now in range(1, 6):
                y_on_noisy = y_on_ri + rng.normal(0.0, 0.5 / np.sqrt(2.0), size=y_on_ri.shape).astype(np.float32)
                dn.fit(y_on_noisy, y_on_ri, batch_size=64, epochs=1, shuffle=False, verbose=0)
                if ep_now in (1, 5):
                    p_dn_o = eval_dn(dn)
                    mtag = f"DnCNN_Official_SelfSup_{ep_now}Ep"
                    for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                        idx = np.where(ev["snr_db"] == snr)[0]
                        mse_rows.append({"shift": sh_tag, "rep": rep, "track": "Track1", "pilot_overhead": "2/14 (14.3%)", "method": mtag, "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], p_dn_o[idx])})
                    if rep == 0 and ep_now == 5:
                        for br in eval_ber_bler_np(p_dn_o, ev, ldpc_bundle):
                            ber_rows.append({"shift": sh_tag, "method": mtag, **br})

            print(f"    Finished rep={rep} TF Official baselines for {sh_tag}")

        df_tmp = pd.DataFrame([r for r in mse_rows if r["shift"] == sh_tag])
        for m in df_tmp["method"].unique():
            sm = df_tmp[df_tmp["method"] == m]
            p = [f"{int(s)}dB:{sm[sm['snr_db']==s]['complex_mse'].mean():.5f}±{sm[sm['snr_db']==s]['complex_mse'].std(ddof=0):.5f}" for s in [5.0, 10.0, 15.0, 20.0]]
            print(f"  [TF Official {sh_tag}] {m:<32} -> " + " | ".join(p))

    pd.DataFrame(mse_rows).to_csv(od / "f3_tf_official_mse.csv", index=False)
    pd.DataFrame(ber_rows).to_csv(od / "f3_tf_official_ber_bler.csv", index=False)


# ---------------------------------------------------------------------------
# PART 2: PyTorch Methods (Ours FastAutoGate v2, Oracles, Classical, PseudoLabel)
# ---------------------------------------------------------------------------
def run_torch_methods(dd: Path, cd: Path, od: Path, ldpc_bundle, device: str):
    import torch
    from channel_adapt.baselines import (
        apply_joint_lmmse_batched,
        apply_sequential_almmse,
        extract_pilot_ls,
        fit_oracle_joint_cov,
        fit_oracle_separable_cov,
        ls_bilinear_estimate,
    )
    from channel_adapt.fast_autogate import (
        FastAutoGateConfig,
        compute_offline_pilot_stats,
        predict_track2_general,
        run_online_fast_autogate,
    )
    from channel_adapt.online_trainers import _pilot_mask_tensor
    from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2
    from channel_adapt.semiblind_em import solve_2d_wiener_pcg
    from channel_adapt.symbol_recovery import qpsk_hard_recovery, qpsk_soft_posterior

    dev = torch.device(device)
    mse_rows, ber_rows = [], []

    def _pred_t1(m, y, s, pilots):
        hp = extract_pilot_ls(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))

    @torch.no_grad()
    def predict_full_np(pred_fn, ev_data):
        y_all, snr_all = torch.from_numpy(ev_data["y"]), ev_data["snr_db"]
        out = np.zeros_like(ev_data["h"])
        for snr in sorted(np.unique(snr_all).tolist()):
            idx = np.where(snr_all == snr)[0]
            for s in range(0, len(idx), 256):
                bi = idx[s : s + 256]
                out[bi] = pred_fn(y_all[bi].to(dev), float(snr)).cpu().numpy()
        return out

    @torch.no_grad()
    def soft_em_classic(y, pilots, rf, rt, nv):
        h_cur = apply_sequential_almmse(extract_pilot_ls(y, pilots), rf, rt, nv)
        for _ in range(3):
            xb, vx, _ = qpsk_soft_posterior(y, h_cur, pilots, nv)
            eff = torch.clamp(float(nv) + (h_cur.real.square() + h_cur.imag.square()) * vx, min=1e-5)
            h_cur = solve_2d_wiener_pcg((y * torch.conj(xb)) / eff.to(torch.complex64), (xb.real.square() + xb.imag.square()) / eff, rt, rf, num_cg_iters=12)
        return h_cur

    def run_naive_pl(t1_b, yp, sp, pilots):
        m = copy.deepcopy(t1_b).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
        for s in range(0, yp.shape[0], 32):
            yb, sb = yp[s:s+32].to(dev), sp[s:s+32].to(dev)
            nv = torch.pow(10.0, -sb / 10.0)
            hp = extract_pilot_ls(yb, pilots)
            ho = torch.zeros_like(yb); ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            pm = _pilot_mask_tensor(yb.shape[0], dev)
            m.eval()
            with torch.no_grad():
                hh = m(ho, pm, nv)
                xh, _ = qpsk_hard_recovery(yb, hh, pilots, nv)
                rpl = yb / xh
                rpl[:, 3, :], rpl[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            m.train(); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = m(ho, pm, nv)
                d = (rpl - pr).real.square() + (rpl - pr).imag.square()
                loss = d.mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
        return m.eval()

    def run_sup_oracle(t1_b, yp, hp_true, sp, pilots):
        m = copy.deepcopy(t1_b).to(dev)
        ema = copy.deepcopy(m).eval()
        opt = torch.optim.AdamW(m.parameters(), lr=5.5e-4, weight_decay=1e-4)
        for s in range(0, yp.shape[0], 32):
            yb, hb, sb = yp[s:s+32].to(dev), hp_true[s:s+32].to(dev), sp[s:s+32].to(dev)
            nv = torch.pow(10.0, -sb / 10.0)
            bsz = yb.shape[0]
            hp = extract_pilot_ls(yb, pilots)
            ho = torch.zeros_like(yb); ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
            syn = torch.empty((bsz,), device=dev).uniform_(0.0, 12.0)
            add = torch.clamp(torch.pow(10.0, -syn / 10.0) - nv, min=0.0)
            std = torch.sqrt(add / 2.0).view(bsz, 1, 1)
            hon = ho + torch.complex(torch.randn(ho.shape, device=dev) * std, torch.randn(ho.shape, device=dev) * std)
            hin, htgt, nvin = torch.cat([ho, hon], 0), torch.cat([hb, hb], 0), torch.cat([nv, nv + add], 0)
            m.train(); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = m(hin, _pilot_mask_tensor(2 * bsz, dev), nvin)
                d = (htgt - pr).real.square() + (htgt - pr).imag.square()
                w = (1.0 / (nvin + 0.04)).view(2 * bsz, 1, 1)
                loss = torch.sum(d * w) / (w.sum() * NUM_SYMBOLS * NUM_SUBCARRIERS)
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
            with torch.no_grad():
                for pe, pw in zip(ema.parameters(), m.parameters()):
                    pe.data.mul_(0.94).add_(pw.data, alpha=0.06)
        return ema.eval()

    print("\n" + "=" * 98)
    print(f"[F3.2 STRICTLY INDEPENDENT 3-REPEAT VERIFICATION] Ours FastAutoGate v2 + Oracles + LDPC Error Counts")
    print("=" * 98)

    for sh_tag, tr_f, on_tmpl, test_f in [
        ("uma_to_umi", "uma_offline_train.h5", "umi_f3_online_rep{}.h5", "umi_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt2_f3_online_rep{}.h5", "rt2_f3_final_test.h5"),
    ]:
        print(f"\n>>> [F3.2 Independent] Scenario: {sh_tag}")
        tr = load_dataset_h5(dd / tr_f)
        ev = load_h5(dd / test_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)
        off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))

        # Fit target Oracle covariances on rep0 online stream
        st0 = load_h5(dd / on_tmpl.format(0))
        rf_t, rt_t = fit_oracle_separable_cov(torch.from_numpy(st0["h"]).to(dev))
        rhp_t, rpp_t = fit_oracle_joint_cov(torch.from_numpy(st0["h"]).to(dev))

        # Static baselines + Perfect CSI BER/BLER
        for mname, trk, pred_np, do_ber in [
            ("LS_Bilinear", "Track1", predict_full_np(lambda y, s: ls_bilinear_estimate(y, pilots), ev), True),
            ("ALMMSE_TargetOracle", "Oracle", predict_full_np(lambda y, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), rf_t, rt_t, 10**(-s/10)), ev), True),
            ("JointLMMSE_TargetOracle", "Oracle", predict_full_np(lambda y, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), rhp_t, rpp_t, 10**(-s/10)), ev), False),
            ("SoftEM_Classical", "Track2", predict_full_np(lambda y, s: soft_em_classic(y, pilots, rf_t, rt_t, 10**(-s/10)), ev), False),
            ("Perfect_CSI", "Oracle", ev["h"], True),
        ]:
            if mname != "Perfect_CSI":
                for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                    idx = np.where(ev["snr_db"] == snr)[0]
                    mse_rows.append({"shift": sh_tag, "rep": 0, "track": trk, "pilot_overhead": "2/14 (14.3%)", "method": mname, "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], pred_np[idx])})
            if do_ber:
                for br in eval_ber_bler_np(pred_np, ev, ldpc_bundle):
                    ber_rows.append({"shift": sh_tag, "method": mname, **br})

        # 3 Truly Independent Repeats (3 independent offline inits x 3 independent online streams!)
        for rep in range(3):
            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36).to(dev)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32).to(dev)
            t1_b.load_state_dict(torch.load(cd / f"udd_v2_{sh_tag}_init{rep}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(cd / f"neural_em_{sh_tag}_init{rep}.pt", map_location=dev, weights_only=True))
            t1_b.eval(); t2_b.eval()

            st = load_h5(dd / on_tmpl.format(rep))
            yo, ho, so = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["snr_db"])

            # Frozen
            p1_f = predict_full_np(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev)
            p2_f = predict_full_np(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev)

            torch.manual_seed(3000 + rep * 53); np.random.seed(3000 + rep * 53)
            m_pl = run_naive_pl(t1_b, yo, so, pilots)
            p_pl = predict_full_np(lambda y, s: _pred_t1(m_pl, y, s, pilots), ev)

            torch.manual_seed(3000 + rep * 53); np.random.seed(3000 + rep * 53)
            m_sup = run_sup_oracle(t1_b, yo, ho, so, pilots)
            p_sup = predict_full_np(lambda y, s: _pred_t1(m_sup, y, s, pilots), ev)

            torch.manual_seed(3000 + rep * 53); np.random.seed(3000 + rep * 53)
            cfg = FastAutoGateConfig(online_em_iters=FIXED_EM_ITERS, device=device)
            o_fg = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg)
            p1_o = predict_full_np(lambda y, s: _pred_t1(o_fg["t1_model"], y, s, pilots), ev)
            p2_o = predict_full_np(lambda y, s: predict_track2_general(o_fg["t1_model"], o_fg["t2_model"], y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev)

            for mname, trk, pnp, do_ber in [
                ("Ours_T1_Frozen", "Track1", p1_f, False),
                ("Ours_T2_Frozen", "Track2", p2_f, False),
                ("PseudoLabel_Online", "Track1", p_pl, False),
                ("Supervised_Online_Oracle", "Oracle", p_sup, False),
                ("Ours_T1_Online", "Track1", p1_o, rep == 0),
                ("Ours_T2_Online", "Track2", p2_o, rep == 0),
            ]:
                for snr in [0.0, 5.0, 10.0, 15.0, 20.0]:
                    idx = np.where(ev["snr_db"] == snr)[0]
                    mse_rows.append({"shift": sh_tag, "rep": rep, "track": trk, "pilot_overhead": "2/14 (14.3%)", "method": mname, "snr_db": snr, "complex_mse": complex_mse_np(ev["h"][idx], pnp[idx])})
                if do_ber:
                    for br in eval_ber_bler_np(pnp, ev, ldpc_bundle):
                        ber_rows.append({"shift": sh_tag, "method": mname, **br})

        df_tmp = pd.DataFrame([r for r in mse_rows if r["shift"] == sh_tag])
        for m in df_tmp["method"].unique():
            sm = df_tmp[df_tmp["method"] == m]
            p = [f"{int(s)}dB:{sm[sm['snr_db']==s]['complex_mse'].mean():.5f}±{sm[sm['snr_db']==s]['complex_mse'].std(ddof=0):.5f}" for s in [5.0, 10.0, 15.0, 20.0]]
            print(f"  [F3.2 {sh_tag}] {m:<26} -> " + " | ".join(p))

    pd.DataFrame(mse_rows).to_csv(od / "f3_torch_indep_mse.csv", index=False)
    pd.DataFrame(ber_rows).to_csv(od / "f3_torch_indep_ber_bler.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="all", choices=["all", "tf_baselines", "torch_ours"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--out-dir", type=str, default="runs/final_f3_indep")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, cd, od = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import Demapper

    n_bits = len(DATA_SYM_INDICES) * NUM_SUBCARRIERS * NUM_BITS_PER_SYMBOL
    k_bits = int(CODERATE * n_bits)
    with tf.device("/CPU:0"):
        _enc = LDPC5GEncoder(k_bits, n_bits)
        _dec = LDPC5GDecoder(_enc, hard_out=True, num_iter=20)
        _dem = Demapper("app", "qam", NUM_BITS_PER_SYMBOL)
    ldpc_bundle = (_dem, _dec)

    if args.part in ("all", "tf_baselines"):
        run_official_tf_baselines(dd, od, ldpc_bundle)
    if args.part in ("all", "torch_ours"):
        run_torch_methods(dd, cd, od, ldpc_bundle, args.device)
    print(f"\nFinished F3 part={args.part}, saved to {od}")


if __name__ == "__main__":
    main()
