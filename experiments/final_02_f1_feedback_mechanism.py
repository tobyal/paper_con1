"""Final Supplementary Experiment F1: Core Feedback Mechanism Verification.

Isolates HOW intra-frame channel refinement (T2) improves inter-frame online learning (T1)
via 3 strictly controlled groups (ALL keeping T1 & T2 inference at FIXED num_em_iters=2,
ALL freezing T2 weights, updating ONLY T1, with IDENTICAL offline init, online stream,
update budget, mask [3,10]+SNR-inj, loss weights, AND matched update batches with conf_gate=0
so confidence filtering introduces ZERO batch-selection confounder!):

  A. Independent          : Symbol recovery from T1 -> supervision R_T1 = Y / X_hat_T1
  B. Symbol-Assisted      : Symbol recovery from T2 -> supervision R_T2 = Y / X_hat_T2
  C. Refinement-Assisted  : Symbol recovery from T2 -> hybrid supervision of R_T2 and
                            continuous refined channel H_hat_T2 (alpha = nv^2 / (nv^2 + 0.18^2))

Plus Frozen reference (0 updates) to measure net online gain on BOTH T1 and frozen T2!

Evaluated over 3 TRULY INDEPENDENT REPEATS (3 independent offline initializations x
3 independent online streams x 3 training seeds) on strictly unseen final test sets:
  - UMa -> UMi (normal 10-15 dB online stream)
  - UMa -> UMi (5 dB online stream)
  - RT4 -> RT2 (normal 10-15 dB online stream)
  - RT4 -> RT2 (5 dB online stream)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch

from channel_adapt.baselines import extract_pilot_ls
from channel_adapt.data_gen import DATA_SYM_INDICES, PILOT_SYM_INDICES, load_dataset_h5
from channel_adapt.fast_autogate import (
    FastAutoGateConfig,
    compute_offline_pilot_stats,
    predict_track2_general,
    run_online_fast_autogate,
)
from channel_adapt.metrics import complex_mse_torch
from channel_adapt.online_trainers import _pilot_mask_tensor
from channel_adapt.qam_and_simo import qam_soft_posterior
from channel_adapt.round2_models import FullFrameNeuralEMNet, UnifiedDDNetV2

FIXED_EM_ITERS = 2


def load_h5(p: Path) -> Dict[str, np.ndarray]:
    with h5py.File(p, "r") as hf:
        return {k: hf[k][:] for k in hf.keys()}


def _pred_t1(m, y, s, pilots):
    hp = extract_pilot_ls(y, pilots)
    ho = torch.zeros_like(y)
    ho[:, PILOT_SYM_INDICES[0], :] = hp[:, 0, :]
    ho[:, PILOT_SYM_INDICES[1], :] = hp[:, 1, :]
    return m(ho, _pilot_mask_tensor(y.shape[0], y.device), 10.0 ** (-s / 10.0))


@torch.no_grad()
def eval_grid(predict_fn, data: Dict[str, np.ndarray], device: str = "cuda", batch_size: int = 256) -> Dict[float, float]:
    dev = torch.device(device)
    h_all, y_all, snr_all = torch.from_numpy(data["h"]), torch.from_numpy(data["y"]), data["snr_db"]
    res: Dict[float, float] = {}
    for snr in sorted(np.unique(snr_all).tolist()):
        idx = np.where(snr_all == snr)[0]
        mses = []
        for s in range(0, len(idx), batch_size):
            b = idx[s : s + batch_size]
            mses.append(float(complex_mse_torch(h_all[b].to(dev), predict_fn(y_all[b].to(dev), float(snr))).item()))
        res[float(snr)] = float(np.mean(mses))
    return res


@torch.no_grad()
def measure_effective_supervision_quality(
    t1: UnifiedDDNetV2,
    t2: FullFrameNeuralEMNet,
    stream: Dict[str, np.ndarray],
    pilots: torch.Tensor,
    device: str = "cuda",
    max_samples: int = 2048,
) -> Dict[str, float]:
    """Measure exact supervision target MSE & SER on stream batches (strictly post-hoc diagnostic!)."""
    dev = torch.device(device)
    t1.eval(); t2.eval()
    dm = torch.zeros((14, 72), dtype=torch.bool, device=dev)
    for si in DATA_SYM_INDICES:
        dm[si, :] = True

    y_all = torch.from_numpy(stream["y"][:max_samples])
    h_all = torch.from_numpy(stream["h"][:max_samples])
    x_all = torch.from_numpy(stream["x"][:max_samples])
    s_all = torch.from_numpy(stream["snr_db"][:max_samples])

    ser_a, ser_b, mse_a, mse_b, mse_ht1, mse_ht2, mse_c = [], [], [], [], [], [], []
    for st in range(0, len(y_all), 128):
        yb, hb, xb, sb = y_all[st:st+128].to(dev), h_all[st:st+128].to(dev), x_all[st:st+128].to(dev), s_all[st:st+128].to(dev)
        bsz = yb.shape[0]
        nv = torch.pow(10.0, -sb / 10.0)
        hp = extract_pilot_ls(yb, pilots)
        ho = torch.zeros_like(yb)
        ho[:, 3, :], ho[:, 10, :] = hp[:, 0, :], hp[:, 1, :]
        h1 = t1(ho, _pilot_mask_tensor(bsz, dev), nv).to(torch.complex64)
        h2 = predict_track2_general(t1, t2, yb, pilots, nv, qam_order=4, num_em_iters=FIXED_EM_ITERS).to(torch.complex64)

        _, xh1, _, _ = qam_soft_posterior(yb, h1, pilots, nv, qam_order=4)
        _, xh2, _, _ = qam_soft_posterior(yb, h2, pilots, nv, qam_order=4)
        dm_b = dm.unsqueeze(0).expand(bsz, -1, -1)

        e1 = (torch.abs(xb.real - xh1.real) > 1e-3) | (torch.abs(xb.imag - xh1.imag) > 1e-3)
        e2 = (torch.abs(xb.real - xh2.real) > 1e-3) | (torch.abs(xb.imag - xh2.imag) > 1e-3)
        ser_a.append(float(e1[dm_b].float().mean().item()))
        ser_b.append(float(e2[dm_b].float().mean().item()))

        r1 = yb / xh1
        r2 = yb / xh2
        tau2 = 0.18 * 0.18
        alpha = (nv.square() / (nv.square() + tau2)).view(bsz, 1, 1)
        # Effective hybrid target of C: (1 - alpha) * R_T2 + alpha * H_T2 (equivalent minimum-variance target)
        r_hyb = (1.0 - alpha).to(torch.complex64) * r2 + alpha.to(torch.complex64) * h2

        for arr, pred in [(mse_a, r1), (mse_b, r2), (mse_ht1, h1), (mse_ht2, h2), (mse_c, r_hyb)]:
            d = (pred - hb).real.square() + (pred - hb).imag.square()
            arr.append(float(d[dm_b].mean().item()))

    return {
        "ser_T1_pct": 100.0 * float(np.mean(ser_a)),
        "ser_T2_pct": 100.0 * float(np.mean(ser_b)),
        "sup_mse_A_RT1": float(np.mean(mse_a)),
        "sup_mse_B_RT2": float(np.mean(mse_b)),
        "sup_mse_HT1_pure": float(np.mean(mse_ht1)),
        "sup_mse_HT2_pure": float(np.mean(mse_ht2)),
        "sup_mse_C_hybrid": float(np.mean(mse_c)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="runs/final_inits/checkpoints")
    parser.add_argument("--out-dir", type=str, default="runs/final_f1_feedback")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dd, cd, od = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    print("=" * 98)
    print(f"[F1 FEEDBACK MECHANISM] A. Independent vs B. Symbol-Assisted vs C. Refinement-Assisted")
    print(f"  3 Truly Independent Repeats (3 offline inits x 3 online streams) | T2 FROZEN | FIXED em={FIXED_EM_ITERS}")
    print("=" * 98)

    regimes = [
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_umi_10_15db", "umi_f3_online_rep{}.h5", "umi_f3_final_test.h5"),
        ("uma_to_umi", "uma_offline_train.h5", "uma_to_umi_5db", "umi_f3_online_5db_rep{}.h5", "umi_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_to_rt2_10_15db", "rt2_f3_online_rep{}.h5", "rt2_f3_final_test.h5"),
        ("rt4_to_rt2", "rt4_offline_train.h5", "rt4_to_rt2_5db", "rt2_f3_online_5db_rep{}.h5", "rt2_f3_final_test.h5"),
    ]

    # Note: conf_gate=0.0 across A/B/C eliminates batch-skipping confounder at 5 dB & 10-15 dB
    # so ALL 3 groups execute the EXACT SAME update count on the EXACT SAME batches!
    groups = [
        ("A_Independent", FastAutoGateConfig(
            sup_source="t1", refine_tau=0.0, t2_policy="never", conf_gate=0.0,
            online_em_iters=FIXED_EM_ITERS, mask_strategy="fixed_pilot_snr", device=args.device,
        )),
        ("B_Symbol_Assisted", FastAutoGateConfig(
            sup_source="t2", refine_tau=0.0, t2_policy="never", conf_gate=0.0,
            online_em_iters=FIXED_EM_ITERS, mask_strategy="fixed_pilot_snr", device=args.device,
        )),
        ("C_Refinement_Assisted", FastAutoGateConfig(
            sup_source="t2", refine_tau=0.18, t2_policy="never", conf_gate=0.0,
            online_em_iters=FIXED_EM_ITERS, mask_strategy="fixed_pilot_snr", device=args.device,
        )),
    ]

    eval_rows, online_rows, sup_diag_rows = [], [], []
    curves_dump: Dict[str, Dict] = {}

    for base_name, off_f, tag, on_tmpl, test_f in regimes:
        tr = load_dataset_h5(dd / off_f)
        pilots = torch.from_numpy(tr["pilots"]).to(dev)
        off_stats = compute_offline_pilot_stats(torch.from_numpy(tr["h"][:4000]))
        ev = load_h5(dd / test_f)

        curves_dump[tag] = {}
        agg = {g: {"T1": [], "T2": [], "auc1": [], "auc2": [], "ser": []} for g in ["Frozen", "A_Independent", "B_Symbol_Assisted", "C_Refinement_Assisted"]}

        for rep in range(3):
            t1_b = UnifiedDDNetV2(channels=36, num_blocks=5, snr_dim=36).to(dev)
            t2_b = FullFrameNeuralEMNet(channels=32, num_blocks=5, snr_dim=32).to(dev)
            t1_b.load_state_dict(torch.load(cd / f"udd_v2_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t2_b.load_state_dict(torch.load(cd / f"neural_em_{base_name}_init{rep}.pt", map_location=dev, weights_only=True))
            t1_b.eval(); t2_b.eval()

            st = load_h5(dd / on_tmpl.format(rep))
            yo, ho, xo, so = torch.from_numpy(st["y"]), torch.from_numpy(st["h"]), torch.from_numpy(st["x"]), torch.from_numpy(st["snr_db"])

            # Measure initial supervision quality on stream rep=0
            if rep == 0:
                diag = measure_effective_supervision_quality(t1_b, t2_b, st, pilots, args.device)
                sup_diag_rows.append({"regime": tag, **diag})
                print(
                    f"\n>>> [F1 {tag}] Init Supervision Quality: SER(T1->T2)={diag['ser_T1_pct']:.2f}%->{diag['ser_T2_pct']:.2f}% | "
                    f"TargetMSE A(R_T1)={diag['sup_mse_A_RT1']:.5f} | B(R_T2)={diag['sup_mse_B_RT2']:.5f} | "
                    f"Pure(H_T2)={diag['sup_mse_HT2_pure']:.5f} | C(Hybrid)={diag['sup_mse_C_hybrid']:.5f}"
                )

            # Frozen baseline (for this independent offline init!)
            r1_f = eval_grid(lambda y, s: _pred_t1(t1_b, y, s, pilots), ev, args.device)
            r2_f = eval_grid(lambda y, s: predict_track2_general(t1_b, t2_b, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)
            agg["Frozen"]["T1"].append(r1_f); agg["Frozen"]["T2"].append(r2_f)
            for trk, rdict in [("T1", r1_f), ("T2", r2_f)]:
                for snr, v in rdict.items():
                    eval_rows.append({"regime": tag, "rep": rep, "group": "Frozen", "estimator": trk, "snr_db": snr, "complex_mse": v})

            # 3 Controlled Groups (A, B, C)
            for gname, cfg in groups:
                torch.manual_seed(1000 + rep * 37)
                np.random.seed(1000 + rep * 37)
                out = run_online_fast_autogate(t1_b, t2_b, yo, ho, so, pilots, off_stats, cfg, x_stream=xo)
                m1, m2 = out["t1_model"], out["t2_model"]
                r1 = eval_grid(lambda y, s: _pred_t1(m1, y, s, pilots), ev, args.device)
                r2 = eval_grid(lambda y, s: predict_track2_general(m1, m2, y, pilots, 10**(-s/10), qam_order=4, num_em_iters=FIXED_EM_ITERS), ev, args.device)

                auc1 = float(np.mean(out["batch_mses_t1"]))
                auc2 = float(np.mean(out["batch_mses_t2"]))
                ser_m = 100.0 * float(np.mean(out["batch_ser_sup"]))
                agg[gname]["T1"].append(r1); agg[gname]["T2"].append(r2)
                agg[gname]["auc1"].append(auc1); agg[gname]["auc2"].append(auc2); agg[gname]["ser"].append(ser_m)

                for trk, rdict in [("T1", r1), ("T2", r2)]:
                    for snr, v in rdict.items():
                        eval_rows.append({"regime": tag, "rep": rep, "group": gname, "estimator": trk, "snr_db": snr, "complex_mse": v})
                online_rows.append({
                    "regime": tag, "rep": rep, "group": gname,
                    "n_t1_upd": out["n_t1_upd"], "n_conf_skip": out["n_conf_skip"],
                    "online_auc_t1": auc1, "online_auc_t2": auc2,
                    "online_final_t1": float(np.mean(out["batch_mses_t1"][-20:])),
                    "online_final_t2": float(np.mean(out["batch_mses_t2"][-20:])),
                    "mean_sup_ser_pct": ser_m, "adapt_sec": out["elapsed_sec"],
                })
                if rep == 0:
                    curves_dump[tag][gname] = {
                        "batch_mses_t1": out["batch_mses_t1"],
                        "batch_mses_t2": out["batch_mses_t2"],
                        "batch_ser_sup": out["batch_ser_sup"],
                    }

        for gname in ["Frozen", "A_Independent", "B_Symbol_Assisted", "C_Refinement_Assisted"]:
            for trk in ["T1", "T2"]:
                rl = agg[gname][trk]
                s05 = f"{np.mean([d[5.0] for d in rl]):.5f}±{np.std([d[5.0] for d in rl]):.5f}"
                s10 = f"{np.mean([d[10.0] for d in rl]):.5f}±{np.std([d[10.0] for d in rl]):.5f}"
                s15 = f"{np.mean([d[15.0] for d in rl]):.5f}±{np.std([d[15.0] for d in rl]):.5f}"
                s20 = f"{np.mean([d[20.0] for d in rl]):.5f}±{np.std([d[20.0] for d in rl]):.5f}"
                extra = f" | AUC1={np.mean(agg[gname]['auc1']):.5f} | SER={np.mean(agg[gname]['ser']):.2f}%" if (trk == "T1" and gname != "Frozen") else ""
                print(f"  {gname:<22} [{trk}] -> 5dB:{s05} | 10dB:{s10} | 15dB:{s15} | 20dB:{s20}{extra}")

    pd.DataFrame(eval_rows).to_csv(od / "f1_eval_results.csv", index=False)
    pd.DataFrame(online_rows).to_csv(od / "f1_online_summary.csv", index=False)
    pd.DataFrame(sup_diag_rows).to_csv(od / "f1_supervision_quality.csv", index=False)
    with open(od / "f1_causal_curves.json", "w") as f:
        json.dump(curves_dump, f)
    print(f"\nSaved F1 results to {od}")


if __name__ == "__main__":
    main()
