# paper_con1 — Label-Free Online Adaptation of OFDM Channel Estimators

Open-ended AutoResearch investigation into label-free, zero-extra-pilot online adaptation of OFDM channel estimators under dynamic wireless environments, benchmarked against **ChannelMAE (INFOCOM 2026)** on NVIDIA RTX A6000 with Sionna 1.0.1.

## Key Highlights (Complex MSE / NMSE)

- **Track 1 (Strict Pilot-Only Inference $\hat{H}(\hat{H}_p)$, `R3_UnifiedDDV2_RobustGate`, 0.28M params, 0.106 ms/frame)**:
  - Outperforms **target-domain `JointOracleLMMSE`** across the **entire 0–20 dB SNR range** on both `RT4->RT2` (`0.00122 / 0.00058` at 15/20 dB, **-91.3% / -95.8%** vs reproduced `ChannelMAE-TTT`) and `UMa (5 m/s) -> UMi (30 m/s)` (`0.00350 / 0.00192` at 15/20 dB, **-67.8% / -80.7%** vs `ChannelMAE-TTT`).
  - **100% Blind-SNR** parity (<2% gap without knowing test SNR) and **0 dB online zero-degradation protection** via automatic soft-QPSK confidence gating.
  - **Continual 4-City Shift (`RT0->RT3->RT1->RT4->RT2`, 15 dB)**: reduces overall causal online MSE by **93.4%** (`0.00208` vs `0.03145`).
- **Track 2 (Full-Frame Legal Input $\hat{H}(Y, X_p)$, `R3_NeuralEM` Uncoded, 0.20–0.30 ms/frame)**:
  - Eliminates classical Soft-EM's 0 dB feedback divergence (`0.331 -> 0.0166`) and shatters the 2-pilot Doppler floor:
  - `RT4->RT2`: **`0.00051 / 0.00023`** at 15/20 dB (**-96.4% / -98.3%** vs `ChannelMAE-TTT`, -67.6% below `JointOracleLMMSE`).
  - `UMa->UMi (30 m/s)`: **`0.00113 / 0.00053`** at 15/20 dB (**-89.6% / -94.7%** vs `ChannelMAE-TTT`, -74.9% below `JointOracleLMMSE`).
  - Unseen `UMa->TDL-C (1000ns, 30 m/s)`: **`0.00221 / 0.00091`** at 15/20 dB (**-91.3% / -95.9%** vs `ChannelMAE-TTT`, -58.4% below `JointOracleLMMSE`).

See [reports/experiment_report.md](reports/experiment_report.md) for full experimental methodology, ablations, negative findings, and figures.

## Directory Structure

- `src/channel_adapt/`: Sionna data generator (`data_gen.py`), baselines (`baselines.py`), symbol recovery & blind noise estimator (`symbol_recovery.py`), online empirical Bayes LMMSE (`online_lmmse.py`), neural architectures (`neural_models.py`, `round2_models.py`), semi-blind Soft-EM (`semiblind_em.py`), causal online trainers (`online_trainers.py`), and standardized complex MSE metrics (`metrics.py`).
- `experiments/`: `run_00_gen_data.py` through `run_06_round3_robust_neural_em.py` and `run_04_figures.py`.
- `tests/test_fairness_and_math.py`: 6 unit tests verifying complex MSE parity, blind noise estimation, soft QPSK posterior bounds, parameter budgets, and zero-init guarantees.
- `runs/`: Saved CSV/JSON raw experimental metrics and online adaptation curves (large `.pt`/`.h5` checkpoints are gitignored).
- `reports/`: `experiment_report.md` and `figures/*.png`.

## Reproducing All Experiments (RTX A6000)

```bash
python3.11 -m venv .venv
.venv/bin/pip install "tensorflow==2.15.0" "sionna==1.0.1" "numpy<2" scipy pandas h5py pyyaml matplotlib tqdm einops pytest
.venv/bin/pip install "torch>=2.2,<2.6" "numpy<2"
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest -v

# Clone official ChannelMAE for RT CIR data (ray_tracing_data/rt0..rt4)
git clone https://github.com/ChannelMAE/ChannelMAE.git third_party/ChannelMAE

# Generate datasets & run Experiments 01-06 + figures
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u experiments/run_00_gen_data.py --skip-existing
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_01_reproduce.py --epochs 80 --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_02_open_exploration.py --device cuda
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u experiments/run_03_stress_and_continual.py --device cuda
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/run_04_round2_breakthrough.py --only rt --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_04_round2_breakthrough.py --only 3gpp --device cuda
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u experiments/run_05_low_snr_pilot_n2n.py --device cuda
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/run_06_round3_robust_neural_em.py --only rt --device cuda
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u experiments/run_06_round3_robust_neural_em.py --only 3gpp --device cuda
.venv/bin/python experiments/run_04_figures.py
```
