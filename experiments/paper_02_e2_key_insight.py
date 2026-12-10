"""Paper Supplementary Experiment E2 (Key Insight — MOST IMPORTANT, corresponds to Seed Paper Fig. 7).

Proves the core closed-loop synergy thesis:
    Intra-frame channel refinement (T2: NeuralEM) and inter-frame label-free online learning
    (T1: UnifiedDDNetV2 + FastAutoGate) form a mutually reinforcing closed loop via
    self-generated supervision.

Strictly Controlled 4-Group Comparison (identical init, data, objective, sample-selection,
update budget, AND FIXED num_em_iters=2 across all 4 groups!):
  1. Frozen                      : T1 frozen, T2 frozen (no online updates)
  2. Independent Adaptation      : T1 updated using T1's own supervision (R_T1), T2 frozen
  3. Refinement-Assisted Adapt.  : T1 updated using T2's refined supervision (R_T2), T2 frozen
  4. Joint Adaptation (Full)     : T1 updated using T2's refined supervision (R_T2), T2 auto-adapted

All 4 groups evaluate BOTH T1 and T2 (fixed num_em_iters=2) causally at every online batch
AND on held-out target test sets across 0-20 dB SNR, repeated over 3 independent seeds [42, 100, 2026].
Also logs intermediate online supervision quality (SER, raw & gated excess MSE) at every batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.online_trainers import _pilot_mask_tensor
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2

FIXED_EM_ITERS = 2


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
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
            yb, hb = y_all[bidx].to(dev), h_all[bidx].to(dev)
            mses.append(float(complex_mse_torch(hb, predict_fn(yb, float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


@torch.no_grad()
def eval_frozen_causal_stream(
    t1_base: UnifiedDDNetV2,
    t2_base: FullFrameNeuralEMNet,
    y_stream: torch.Tensor,
    h_stream: torch.Tensor,
    x_stream: torch.Tensor,
    snr_stream: torch.Tensor,
    pilots: torch.Tensor,
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict:
    """Evaluate Frozen baseline causally on the exact same online stream batches."""
    from channel_adapt.data_gen import DATA_SYM_INDICES
    from channel_adapt.qam_and_simo import qam_soft_posterior

    dev = torch.device(device)
    t1_base.eval()
    t2_base.eval()
    p_dev = pilots.to(dev)
    dm = torch.zeros((14, 72), dtype=torch.bool, device=dev)
    for si in DATA_SYM_INDICES:
        dm[si, :] = True

    mses_t1, mses_t2, sers_t1, sers_t2, ex_t1, ex_t2 = [], [], [], [], [], []
    for start in range(0, y_stream.shape[0], batch_size):
        yb = y_stream[start : start + batch_size].to(dev)
        hb = h_stream[start : start + batch_size].to(dev)
        xb = x_stream[start : start + batch_size].to(dev)
        snrb = snr_stream[start : start + batch_size].to(dev)
        bsz = yb.shape[0]
        nv = torch.pow(10.0, -snrb / 10.0)
        nv_mean = float(nv.mean().item())
        hp = extract_pilot_ls(yb, p_dev)
        ho = torch.zeros_like(yb)
        ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        pm = _pilot_mask_tensor(bsz, dev)

        h1 = t1_base(ho, pm, nv).to(torch.complex64)
        h2 = predict_track2_general(t1_base, t2_base, yb, p_dev, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS).to(torch.complex64)
        mses_t1.append(float(complex_mse_torch(hb, h1).item()))
        mses_t2.append(float(complex_mse_torch(hb, h2).item()))

        dm_b = dm.unsqueeze(0).expand(bsz, -1, -1)
        for h_ref, ser_l, ex_l in [(h1, sers_t1, ex_t1), (h2, sers_t2, ex_t2)]:
            _, xh, _, _ = qam_soft_posterior(yb, h_ref, p_dev, nv, qam_order=4)
            err = (torch.abs(xb.real - xh.real) > 1e-3) | (torch.abs(xb.imag - xh.imag) > 1e-3)
            ser_l.append(float(err[dm_b].float().mean().item()))
            rr = yb / xh
            dd = (rr - hb).real.square() + (rr - hb).imag.square()
            ex_l.append(float(dd[dm_b].mean().item()) - nv_mean)

    return {
        "batch_mses_t1": mses_t1,
        "batch_mses_t2": mses_t2,
        "batch_ser_t1": sers_t1,
        "batch_ser_t2": sers_t2,
        "batch_raw_excess_t1": ex_t1,
        "batch_raw_excess_t2": ex_t2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--r2-dir", type=str, default="runs/exp04_round2")
    parser.add_argument("--out-dir", type=str, default="runs/paper_e2_key_insight")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, r2d, od = Path(args.data_dir), Path(args.r2_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    def _pred_t1(m, y, s, pilots):
        hp = extract_pilot_ls(y, pilots)
        ho = torch.zeros_like(y)
        ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
        ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
        return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))

    print("=" * 98)
    print(f"[E2 KEY INSIGHT] 4-Group Controlled Bidirectional Synergy Study (FIXED num_em_iters={FIXED_EM_ITERS})")
    print("=" * 98)

    scenarios = [
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_to_rt2", "rt2_online.h5", "rt2_eval.h5", [42, 100, 2026]),
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_umi", "umi_online.h5", "umi_eval.h5", [42, 100, 2026]),
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_tdlc", "tdlc_online.h5", "tdlc_eval.h5", [42, 100, 2026]),
        ("uma_to_umi", "uma_offline_train.h5", "umi_5db_online", "umi_online_5db.h5", "umi_eval.h5", [42, 100, 2026]),
    ]

    all_rows: List[Dict] = []
    online_summary_rows: List[Dict] = []
    curves_dump: Dict[str, Dict] = {}

    cache_off = {}
    for base_name, off_f, sh_tag, st_f, ev_f, seeds in scenarios:
        if base_name not in cache_off:
            tr = load_dataset_h5(dd / off_f)
            pilots = torch.from_numpy(tr["pilots"]).to(dev)
            off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))
            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32)
            t1_b.load_state_dict(torch.load(r2d / "checkpoints" / f"udd_v2_{base_name}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(r2d / "checkpoints" / f"neural_em_{base_name}.pt", map_location=dev, weights_only=True))
            t1_b.to(dev).eval()
            t2_b.to(dev).eval()
            cache_off[base_name] = (pilots, off_stats, t1_b, t2_b)
        pilots, off_stats, t1_b, t2_b = cache_off[base_name]

        st = load_dataset_h5(dd / st_f)
        ev = load_dataset_h5(dd / ev_f)
        y_on = torch.from_numpy(st["y"])
        h_on = torch.from_numpy(st["h"])
        x_on = torch.from_numpy(st["x"])
        s_on = torch.from_numpy(st["snr_db"])

        # Evaluate Frozen once on held-out eval (deterministic!)
        r_froz_t1 = eval_grid(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev, args.device)
        r_froz_t2 = eval_grid(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)

        groups_cfg = [
            ("Independent_Adapt", FastAutoGateConfig(
                sup_source="t1", t2_policy="never", online_em_iters=FIXED_EM_ITERS,
                warmup_full_batches=64, steady_stride=3, aug_times=2, replay_batch=16, use_bf16=True, device=args.device,
            )),
            ("Refinement_Assisted", FastAutoGateConfig(
                sup_source="t2", t2_policy="never", online_em_iters=FIXED_EM_ITERS,
                warmup_full_batches=64, steady_stride=3, aug_times=2, replay_batch=16, use_bf16=True, device=args.device,
            )),
            ("Joint_Adapt", FastAutoGateConfig(
                sup_source="t2", t2_policy="auto_drift", online_em_iters=FIXED_EM_ITERS,
                warmup_full_batches=64, steady_stride=3, aug_times=2, replay_batch=16, use_bf16=True, device=args.device,
            )),
        ]

        curves_dump[sh_tag] = {}
        agg_eval = {g: {"T1": [], "T2": []} for g in ["Frozen", "Independent_Adapt", "Refinement_Assisted", "Joint_Adapt"]}
        agg_online = {g: [] for g in ["Frozen", "Independent_Adapt", "Refinement_Assisted", "Joint_Adapt"]}

        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            perm = torch.randperm(y_on.shape[0])
            yp, hp_s, xp, sp = y_on[perm], h_on[perm], x_on[perm], s_on[perm]

            # 1. Frozen causal stream stats
            fr_out = eval_frozen_causal_stream(t1_b, t2_b, yp, hp_s, xp, sp, pilots, batch_size=32, device=args.device)
            agg_eval["Frozen"]["T1"].append(r_froz_t1)
            agg_eval["Frozen"]["T2"].append(r_froz_t2)
            fr_sum = {
                "shift": sh_tag, "seed": sd, "group": "Frozen",
                "online_auc_t1": float(np.mean(fr_out["batch_mses_t1"])),
                "online_final_t1": float(np.mean(fr_out["batch_mses_t1"][-20:])),
                "online_auc_t2": float(np.mean(fr_out["batch_mses_t2"])),
                "online_final_t2": float(np.mean(fr_out["batch_mses_t2"][-20:])),
                "mean_sup_ser": float(np.mean(fr_out["batch_ser_t1"])),
                "mean_sup_raw_excess": float(np.mean(fr_out["batch_raw_excess_t1"])),
                "mean_sup_gated_excess": float(np.mean(fr_out["batch_raw_excess_t1"])),
                "t2_triggered": False, "n_t1_upd": 0, "n_t2_upd": 0, "adapt_sec": 0.0,
            }
            agg_online["Frozen"].append(fr_sum)
            online_summary_rows.append(fr_sum)
            for trk, rdict in [("T1", r_froz_t1), ("T2", r_froz_t2)]:
                for snr, cmse in rdict.items():
                    all_rows.append({"shift": sh_tag, "seed": sd, "group": "Frozen", "estimator": trk, "snr_db": snr, "complex_mse": cmse})
            if sd == seeds[0]:
                curves_dump[sh_tag]["Frozen"] = fr_out

            # 2-4. Adaptation groups
            for gname, cfg in groups_cfg:
                torch.manual_seed(sd)
                np.random.seed(sd)
                out = run_online_fast_autogate(t1_b, t2_b, yp, hp_s, sp, pilots, off_stats, cfg, x_stream=xp)
                m1, m2 = out["t1_model"], out["t2_model"]
                r1 = eval_grid(lambda y, s: _pred_t1(m1, y, s, pilots), ev, args.device)
                r2 = eval_grid(lambda y, s: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
                agg_eval[gname]["T1"].append(r1)
                agg_eval[gname]["T2"].append(r2)
                for trk, rdict in [("T1", r1), ("T2", r2)]:
                    for snr, cmse in rdict.items():
                        all_rows.append({"shift": sh_tag, "seed": sd, "group": gname, "estimator": trk, "snr_db": snr, "complex_mse": cmse})

                g_sum = {
                    "shift": sh_tag, "seed": sd, "group": gname,
                    "online_auc_t1": float(np.mean(out["batch_mses_t1"])),
                    "online_final_t1": float(np.mean(out["batch_mses_t1"][-20:])),
                    "online_auc_t2": float(np.mean(out["batch_mses_t2"])),
                    "online_final_t2": float(np.mean(out["batch_mses_t2"][-20:])),
                    "mean_sup_ser": float(np.mean(out["batch_ser_sup"])),
                    "mean_sup_raw_excess": float(np.mean(out["batch_sup_raw_excess"])),
                    "mean_sup_gated_excess": float(np.mean(out["batch_sup_gated_excess"])),
                    "t2_triggered": bool(out["t2_triggered"]),
                    "n_t1_upd": int(out["n_t1_upd"]),
                    "n_t2_upd": int(out["n_t2_upd"]),
                    "adapt_sec": float(out["elapsed_sec"]),
                }
                agg_online[gname].append(g_sum)
                online_summary_rows.append(g_sum)

                if sd == seeds[0]:
                    curves_dump[sh_tag][gname] = {
                        "batch_mses_t1": out["batch_mses_t1"],
                        "batch_mses_t2": out["batch_mses_t2"],
                        "batch_ser_sup": out["batch_ser_sup"],
                        "batch_sup_raw_excess": out["batch_sup_raw_excess"],
                        "batch_sup_gated_excess": out["batch_sup_gated_excess"],
                    }

        print(f"\n--- [E2 Summary | {sh_tag} | 3-Seed Mean ± Std | FIXED num_em_iters={FIXED_EM_ITERS}] ---")
        for gname in ["Frozen", "Independent_Adapt", "Refinement_Assisted", "Joint_Adapt"]:
            on_l = agg_online[gname]
            auc1 = np.mean([d["online_auc_t1"] for d in on_l])
            auc2 = np.mean([d["online_auc_t2"] for d in on_l])
            ser_m = np.mean([d["mean_sup_ser"] for d in on_l]) * 100.0
            ex_m = np.mean([d["mean_sup_raw_excess"] for d in on_l])
            for trk in ["T1", "T2"]:
                r_l = agg_eval[gname][trk]
                s15 = f"{np.mean([d[15.0] for d in r_l]):.5f}±{np.std([d[15.0] for d in r_l]):.5f}"
                s20 = f"{np.mean([d[20.0] for d in r_l]):.5f}±{np.std([d[20.0] for d in r_l]):.5f}"
                s10 = f"{np.mean([d[10.0] for d in r_l]):.5f}±{np.std([d[10.0] for d in r_l]):.5f}"
                s05 = f"{np.mean([d[5.0] for d in r_l]):.5f}±{np.std([d[5.0] for d in r_l]):.5f}"
                extra = f" | OnlineAUC={auc1:.5f}/{auc2:.5f} | SupSER={ser_m:4.2f}% | RawEx={ex_m:.5f}" if trk == "T1" else ""
                print(f"  {gname:<20} [{trk}] -> 5dB:{s05} | 10dB:{s10} | 15dB:{s15} | 20dB:{s20}{extra}")

    pd.DataFrame(all_rows).to_csv(od / "e2_eval_results.csv", index=False)
    pd.DataFrame(online_summary_rows).to_csv(od / "e2_online_summary.csv", index=False)
    with open(od / "e2_causal_curves.json", "w") as f:
        json.dump(curves_dump, f)
    print(f"\nSaved E2 results to {od}")


if __name__ == "__main__":
    main()
