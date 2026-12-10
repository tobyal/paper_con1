"""Experiment 01: Faithful Reproduction of ChannelMAE (INFOCOM 2026) & Classical/Oracle Baselines.

Evaluates on BOTH core benchmark shifts:
  1. Ray-Tracing Shift: RT4 (City5) -> RT2 (City3)  [strictly disjoint 75%/25% CIR splits]
  2. 3GPP Shift:        UMa (5 m/s) -> UMi (30 m/s)

Reports BOTH true complex MSE (NMSE, primary metric) and real-stacked MSE (0.5 * complex MSE,
for 1-to-1 verification against ChannelMAE's published CSVs in third_party/ChannelMAE/plot_figs/results/).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import (
    apply_joint_lmmse_batched,
    apply_separable_lmmse,
    apply_sequential_almmse,
    ddce_baseline,
    extract_pilot_ls,
    fit_oracle_joint_cov,
    fit_oracle_separable_cov,
    genie_persample_lmmse,
    ls_bilinear_estimate,
)
from channel_adapt.data_gen import load_dataset_h5
from channel_adapt.metrics import complex_mse_torch, mse_gain_db
from channel_adapt.neural_models import ChannelMAEReplica, count_parameters
from channel_adapt.online_trainers import pretrain_channelmae, run_online_channelmae


@torch.no_grad()
def eval_model_on_grid(
    predict_fn,
    data: Dict[str, np.ndarray],
    device: str = "cuda",
    batch_size: int = 256,
) -> Dict[float, float]:
    """Evaluate a predictor `predict_fn(y_b, h_b, snr_val)` at each unique SNR in `data`."""
    dev = torch.device(device)
    h_all = torch.from_numpy(data["h"])
    y_all = torch.from_numpy(data["y"])
    snr_all = data["snr_db"]
    res: Dict[float, float] = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            bidx = idx[s : s + batch_size]
            yb = y_all[bidx].to(dev)
            hb = h_all[bidx].to(dev)
            h_pred = predict_fn(yb, hb, float(snr))
            mses.append(float(complex_mse_torch(hb, h_pred).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


def run_supervised_channelmae(
    model: ChannelMAEReplica,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    lr: float = 5e-4,
    encoder_only: bool = True,
    device: str = "cuda",
):
    """Oracle supervised online upper bound (for diagnostic reference ONLY, never a legal method)."""
    dev = torch.device(device)
    m = copy.deepcopy(model).to(dev)
    if encoder_only:
        m.set_ttt_mode(encoder_only=True)
    else:
        for p in m.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    p_dev = pilots.to(dev)
    batch_mses = []
    for s in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[s : s + batch_size].to(dev)
        hb = h_stream[s : s + batch_size].to(dev)
        hp = extract_pilot_ls(yb, p_dev)
        m.eval()
        with torch.no_grad():
            batch_mses.append(float(complex_mse_torch(hb, m.main_branch(hp)).item()))
        m.train()
        opt.zero_grad(set_to_none=True)
        loss = complex_mse_torch(hb, m.main_branch(hp))
        loss.backward()
        opt.step()
    m.eval()
    return m, batch_mses


def run_shift(
    name: str,
    offline_train_path: Path,
    offline_eval_path: Path,
    online_stream_path: Path,
    online_eval_path: Path,
    out_dir: Path,
    epochs: int,
    device: str,
    seed: int = 42,
):
    print(f"\n{'=' * 80}\n[REPRODUCE] Shift: {name}\n{'=' * 80}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = load_dataset_h5(offline_train_path)
    ev_off = load_dataset_h5(offline_eval_path)
    on_st = load_dataset_h5(online_stream_path)
    ev_on = load_dataset_h5(online_eval_path)
    pilots = torch.from_numpy(tr["pilots"]).to(device)

    # Split offline train/val 90/10
    n_tr = tr["h"].shape[0]
    n_val = n_tr // 10
    h_tr = torch.from_numpy(tr["h"][n_val:])
    y_tr = torch.from_numpy(tr["y"][n_val:])
    x_tr = torch.from_numpy(tr["x"][n_val:])
    h_val = torch.from_numpy(tr["h"][:n_val])
    y_val = torch.from_numpy(tr["y"][:n_val])

    # Fit oracle covariances on target online stream (for oracle ALMMSE & JointOracleLMMSE reference)
    h_on_t = torch.from_numpy(on_st["h"]).to(device)
    r_f_on, r_t_on = fit_oracle_separable_cov(h_on_t)
    r_hp_on, r_pp_on = fit_oracle_joint_cov(h_on_t)

    # Fit offline oracle covariances
    r_f_off, r_t_off = fit_oracle_separable_cov(h_tr.to(device))
    r_hp_off, r_pp_off = fit_oracle_joint_cov(h_tr.to(device))

    # 1. Pretrain ChannelMAE Replica
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"channelmae_{name}.pt"

    model = ChannelMAEReplica()
    tot_p, _ = count_parameters(model)
    model.set_ttt_mode(encoder_only=True)
    _, enc_p = count_parameters(model)
    print(f"ChannelMAEReplica params: total={tot_p:,} ({tot_p/1e6:.3f}M), encoder={enc_p:,} ({enc_p/1e6:.3f}M)")

    if ckpt_path.exists():
        print(f"Loading cached pretrained checkpoint {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.to(device)
    else:
        t0 = time.perf_counter()
        hist = pretrain_channelmae(
            model, h_tr, y_tr, x_tr, pilots, h_val, y_val, epochs=epochs, batch_size=64, lr=1e-3, device=device
        )
        print(f"Pretrained ChannelMAE in {time.perf_counter() - t0:.1f}s | best val MSE={min(hist['val_mse']):.6f}")
        torch.save(model.state_dict(), ckpt_path)

    model.eval()
    rows = []

    def log_eval(split_name: str, method: str, res: Dict[float, float]):
        for snr, cmse in res.items():
            rows.append(
                {
                    "shift": name,
                    "split": split_name,
                    "method": method,
                    "snr_db": snr,
                    "complex_mse": cmse,
                    "real_stacked_mse": 0.5 * cmse,
                }
            )
        s_str = " | ".join([f"{int(k)}dB:{v:.5f}({0.5*v:.5f})" for k, v in sorted(res.items())])
        print(f"  [{split_name:<12}] {method:<28} -> {s_str}")

    # Offline evaluation
    print("\n--- Offline Environment Eval (complex_mse (real_stacked_mse)) ---")
    log_eval("offline", "LS", eval_model_on_grid(lambda y, h, s: ls_bilinear_estimate(y, pilots), ev_off, device))
    log_eval(
        "offline",
        "ALMMSE_OracleSep",
        eval_model_on_grid(
            lambda y, h, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), r_f_off, r_t_off, 10 ** (-s / 10)),
            ev_off,
            device,
        ),
    )
    log_eval(
        "offline",
        "JointOracleLMMSE",
        eval_model_on_grid(
            lambda y, h, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), r_hp_off, r_pp_off, 10 ** (-s / 10)),
            ev_off,
            device,
        ),
    )
    log_eval(
        "offline",
        "GenieLMMSE_Paper",
        eval_model_on_grid(
            lambda y, h, s: genie_persample_lmmse(h, extract_pilot_ls(y, pilots), 10 ** (-s / 10)),
            ev_off,
            device,
        ),
    )
    log_eval(
        "offline",
        "ChannelMAE_Offline",
        eval_model_on_grid(lambda y, h, s: model.main_branch(extract_pilot_ls(y, pilots)), ev_off, device),
    )

    # Online target baselines & pre-adapt
    print("\n--- Online Target Eval (complex_mse (real_stacked_mse)) ---")
    log_eval("online_eval", "LS", eval_model_on_grid(lambda y, h, s: ls_bilinear_estimate(y, pilots), ev_on, device))
    log_eval(
        "online_eval",
        "ALMMSE_OracleSep",
        eval_model_on_grid(
            lambda y, h, s: apply_sequential_almmse(extract_pilot_ls(y, pilots), r_f_on, r_t_on, 10 ** (-s / 10)),
            ev_on,
            device,
        ),
    )
    log_eval(
        "online_eval",
        "KronOracleLMMSE",
        eval_model_on_grid(
            lambda y, h, s: apply_separable_lmmse(extract_pilot_ls(y, pilots), r_f_on, r_t_on, 10 ** (-s / 10)),
            ev_on,
            device,
        ),
    )
    log_eval(
        "online_eval",
        "JointOracleLMMSE",
        eval_model_on_grid(
            lambda y, h, s: apply_joint_lmmse_batched(extract_pilot_ls(y, pilots), r_hp_on, r_pp_on, 10 ** (-s / 10)),
            ev_on,
            device,
        ),
    )
    log_eval(
        "online_eval",
        "GenieLMMSE_Paper",
        eval_model_on_grid(
            lambda y, h, s: genie_persample_lmmse(h, extract_pilot_ls(y, pilots), 10 ** (-s / 10)),
            ev_on,
            device,
        ),
    )
    log_eval(
        "online_eval",
        "DDCE_Hard3",
        eval_model_on_grid(lambda y, h, s: ddce_baseline(y, pilots, 10 ** (-s / 10), num_iters=3), ev_on, device),
    )
    pre_res = eval_model_on_grid(lambda y, h, s: model.main_branch(extract_pilot_ls(y, pilots)), ev_on, device)
    log_eval("online_eval", "ChannelMAE_Pretrained", pre_res)

    # 2. Online Adaptation: Official ChannelMAE TTT
    y_on = torch.from_numpy(on_st["y"])
    h_on = torch.from_numpy(on_st["h"])
    x_on = torch.from_numpy(on_st["x"])
    snr_on = torch.from_numpy(on_st["snr_db"])

    out_ttt = run_online_channelmae(
        model,
        y_on,
        h_on,
        x_on,
        snr_on,
        pilots,
        batch_size=32,
        lr=5e-4,
        aug_times=5,
        encoder_only=True,
        masked_only_loss=False,
        soft_conf_weight=False,
        snr_gate_db=5.0,
        device=device,
    )
    m_ttt = out_ttt["model"]
    ttt_res = eval_model_on_grid(lambda y, h, s: m_ttt.main_branch(extract_pilot_ls(y, pilots)), ev_on, device)
    log_eval("online_eval", "ChannelMAE_TTT_Official", ttt_res)
    print(f"    -> ChannelMAE TTT time={out_ttt['elapsed_sec']:.2f}s | online summary={out_ttt['summary']}")
    for s in [0.0, 5.0, 10.0, 15.0, 20.0]:
        pct = 100.0 * (1.0 - ttt_res[s] / pre_res[s])
        print(f"       SNR={int(s):2d}dB: Pre={pre_res[s]:.5f} -> TTT={ttt_res[s]:.5f} ({pct:+.1f}%, {mse_gain_db(pre_res[s], ttt_res[s]):+.2f} dB)")

    # Forgetting check on offline source
    log_eval(
        "offline_forget",
        "ChannelMAE_TTT_Official",
        eval_model_on_grid(lambda y, h, s: m_ttt.main_branch(extract_pilot_ls(y, pilots)), ev_off, device),
    )

    # 3. Oracle Supervised Upper Bounds (EncoderOnly vs FullNet -> exposes frozen-decoder bottleneck!)
    m_sup_enc, curve_sup_enc = run_supervised_channelmae(model, y_on, h_on, pilots, encoder_only=True, device=device)
    log_eval(
        "online_eval",
        "Oracle_Sup_EncOnly",
        eval_model_on_grid(lambda y, h, s: m_sup_enc.main_branch(extract_pilot_ls(y, pilots)), ev_on, device),
    )
    m_sup_full, curve_sup_full = run_supervised_channelmae(model, y_on, h_on, pilots, encoder_only=False, device=device)
    log_eval(
        "online_eval",
        "Oracle_Sup_FullNet",
        eval_model_on_grid(lambda y, h, s: m_sup_full.main_branch(extract_pilot_ls(y, pilots)), ev_on, device),
    )

    # Save curves
    curves = {
        "ChannelMAE_TTT_Official": out_ttt["batch_mses"],
        "Oracle_Sup_EncOnly": curve_sup_enc,
        "Oracle_Sup_FullNet": curve_sup_full,
    }
    with open(out_dir / f"curves_{name}.json", "w") as f:
        json.dump(curves, f)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="runs/exp01_reproduce")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_rt = run_shift(
        "rt4_to_rt2",
        data_dir / "rt4_offline_train.h5",
        data_dir / "rt4_offline_eval.h5",
        data_dir / "rt2_online.h5",
        data_dir / "rt2_eval.h5",
        out_dir,
        epochs=args.epochs,
        device=args.device,
    )
    df_3gpp = run_shift(
        "uma_to_umi",
        data_dir / "uma_offline_train.h5",
        data_dir / "uma_offline_eval.h5",
        data_dir / "umi_online.h5",
        data_dir / "umi_eval.h5",
        out_dir,
        epochs=args.epochs,
        device=args.device,
    )
    df = pd.concat([df_rt, df_3gpp], ignore_index=True)
    df.to_csv(out_dir / "reproduce_results.csv", index=False)
    print(f"\nSaved reproduction results to {out_dir / 'reproduce_results.csv'}")


if __name__ == "__main__":
    main()
