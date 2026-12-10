# paper_con1 — Label-Free Online Adaptation of OFDM Channel Estimators

Open-ended AutoResearch investigation into label-free, zero-extra-pilot online adaptation of OFDM channel estimators under dynamic wireless environments, benchmarked against **ChannelMAE (INFOCOM 2026)** on NVIDIA RTX A6000 with Sionna 1.0.1.

## Key Highlights (Complex MSE / NMSE)

- **Unified Single-Config `FastAutoGate` (Round 4 — zero per-scenario tuning, 3.4–6.1× faster at 14–25 s / 10k TTIs, 3-seed std `<= 1e-5`)**:
  - Uses label-free pilot temporal correlation shift `|Δρ_t|` to auto-freeze `t2` on mild shifts (`RT4->RT2`, `0.000`) and auto-enable Huber + elastic-anchored `t2` co-adaptation on severe Doppler/delay shifts (`UMa->UMi` `0.061`, `UMa->TDL-C` `0.063`), while confidence gating (`conf_gate=0.68`) ensures zero degradation at `0 dB`.
- **Track 1 (Strict Pilot-Only Inference $\hat{H}(\hat{H}_p)$, `UnifiedDDNetV2`, 0.28M params, 0.11 ms/frame)**:
  - Outperforms **target-domain `JointOracleLMMSE`** across the **entire 0–20 dB SNR range** on both `RT4->RT2` (3-seed: **`0.00128±0.00001 / 0.00061±0.00000`** at 15/20 dB, **-95.7%** vs `ChannelMAE-TTT`) and `UMa (5 m/s) -> UMi (30 m/s)` (3-seed: **`0.00352±0.00003 / 0.00205±0.00006`**; `AdapterOnly` with 69.8% fewer trainable params hits **`0.00192`** at 20 dB).
  - **100% Blind-SNR** parity (<2% gap without knowing test SNR) and **Continual 4-City Shift (`RT0->RT3->RT1->RT4->RT2`, 15 dB)**: -93.4% causal MSE (`0.00208` vs `0.03145`).
- **Track 2 (Full-Frame Legal Input $\hat{H}(Y, X_p)$, `FastAutoGate` Uncoded NeuralEM, 0.21–0.31 ms/frame)**:
  - `RT4->RT2` (3-seed, 16.7 s): **`0.00052±0.00001 / 0.00024±0.00000`** at 15/20 dB (**-98.3% / 58.8×** vs `ChannelMAE-TTT`).
  - `UMa->UMi (30 m/s)` (3-seed, 20–25 s): **`0.00104±0.00000 / 0.00046±0.00001`** (`UltraFast` hits **`0.00045`** in 20.1 s — **-95.3% / 21.5×** vs `ChannelMAE-TTT`, beating even LDPC Turbo without decoding!).
  - Unseen `UMa->TDL-C (1000ns, 30 m/s)` (14.1 s): **`0.00218 / 0.00087`** at 15/20 dB (**-96.1% / 25.7×** vs `ChannelMAE-TTT`, -60.3% below `JointOracleLMMSE`).
- **Higher-Order Modulation & Multi-Antenna Generalization (`Exp 08–09`)**:
  - **16-QAM & 64-QAM (zero retraining of 4-QAM weights)**: `UMa->UMi` `0.00070` (16-QAM @ 20 dB, **13.1×** vs `ChannelMAE-TTT`) and `0.00048` (64-QAM @ 25 dB, **19.4×**); `RT4->RT2` `0.00048` (16-QAM @ 20 dB) and `0.00019` (64-QAM @ 25 dB, **97.1×**).
  - **SIMO-4 (`Nr=4` dual-pol ULA, `UMa->UMi`, 14.4 s adapt)**: Track 1 `0.00387 / 0.00210` (-90.2% vs `SIMO4_ChannelMAE_TTT`); Track 2 MRC-EM **`0.03204 / 0.00763 / 0.00276 / 0.00114 / 0.00059`** across 0–20 dB (**36.2×** better than `SIMO4_ChannelMAE_TTT` and **3–4×** below `SIMO4_Oracle_JointLMMSE` at every SNR).

See:
- **[reports/final_verification_report.md](reports/final_verification_report.md)** — Final pre-writing verification (**F1–F3**): decoupled feedback mechanism (`Independent` vs `Symbol-Assisted` vs `Refinement-Assisted`), zero-confounder task-aligned ablation, genuine official TensorFlow baselines (`ReconMAE` 206k, `HA03` LabelPilot +100% pilot, `DnCNN` SelfSup), 3 truly independent offline-init × online-stream repeats on strictly disjoint RT2 CIR (`overlap=0`) & unseen UMi tests, 5G LDPC BER/BLER with raw error counts, and F3.3 report consistency audit.
- **[reports/paper_experiment_report.md](reports/paper_experiment_report.md)** — Paper supplementary evaluation suite (**E1–E9**, matching ChannelMAE INFOCOM 2026 Figs. 6–15).
- **[reports/experiment_report.md](reports/experiment_report.md)** — Rounds 1–4 open-ended exploration log.

## Directory Structure

- `src/channel_adapt/`: Sionna data generator (`data_gen.py`), baselines (`baselines.py`), symbol recovery & blind noise estimator (`symbol_recovery.py`), online empirical Bayes LMMSE (`online_lmmse.py`), neural architectures (`neural_models.py`, `round2_models.py`, `qam_and_simo.py`), semi-blind Soft-EM (`semiblind_em.py`), causal online trainers (`online_trainers.py`, `fast_autogate.py`), and standardized complex MSE metrics (`metrics.py`).
- `experiments/`: `run_00_gen_data.py` through `run_08_qam_and_simo.py` and `run_04_figures.py`.
- `tests/`: 10 unit tests (`test_fairness_and_math.py`, `test_round4_extensions.py`) verifying complex MSE parity, blind noise estimation, 4/16/64-QAM soft posteriors, SIMO-4 MRC, `FastAutoGate`, parameter budgets, and zero-init guarantees.
- `runs/`: Saved CSV/JSON raw experimental metrics and online adaptation curves (large `.pt`/`.h5` checkpoints are gitignored).
- `reports/`: `experiment_report.md` and `figures/fig1..fig5.png`.

## Reproducing All Experiments (RTX A6000)

```bash
python3.11 -m venv .venv
.venv/bin/pip install "tensorflow==2.15.0" "sionna==1.0.1" "numpy<2" scipy pandas h5py pyyaml matplotlib tqdm einops pytest
.venv/bin/pip install "torch>=2.2,<2.6" "numpy<2"
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest -v

# Clone official ChannelMAE for RT CIR data (ray_tracing_data/rt0..rt4)
git clone https://github.com/ChannelMAE/ChannelMAE.git third_party/ChannelMAE

# Generate datasets & run Experiments 01-09 + figures
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u experiments/run_00_gen_data.py --skip-existing
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_01_reproduce.py --epochs 80 --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_02_open_exploration.py --device cuda
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u experiments/run_03_stress_and_continual.py --device cuda
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/run_04_round2_breakthrough.py --only rt --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_04_round2_breakthrough.py --only 3gpp --device cuda
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u experiments/run_05_low_snr_pilot_n2n.py --device cuda
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/run_06_round3_robust_neural_em.py --only rt --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_06_round3_robust_neural_em.py --only 3gpp --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_07_fast_autogate_and_seeds.py --device cuda
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u experiments/run_08_qam_and_simo.py --part qam --device cuda
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/run_08_qam_and_simo.py --part simo --device cuda
.venv/bin/python experiments/run_04_figures.py
```
