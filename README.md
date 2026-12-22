# Neural QEC Decoder Benchmark

A reproducible benchmark suite comparing **Spatial Neural Decoders** (**2D-CNN with CoordConv** and **Message-Passing Syndrome GNN**) against a **Flat Residual MLP** and **Minimum Weight Perfect Matching (MWPM)** on surface codes across distances $d \in \{3, 5, 7\}$.

Maps **logical error rate ($p_L$) vs. physical error rate ($p$)**, automatically extracts **threshold crossings ($p_{\text{th}}$)** and **logical error suppression factors ($\Lambda$)**, and profiles **real-time single-shot (`batch=1`) + TorchScript inference latency (µs/shot)**.

![Spatial Neural Decoders vs. Flat MLP & MWPM](assets/threshold_plot.png)

## Logical Error Suppression Factor ($\Lambda$) & Threshold Estimation

Sub-threshold scaling is fitted automatically via $p_L(d) = C \cdot \Lambda^{-(d+1)/2}$ across code distances, alongside pairwise log-log threshold crossing interpolation (`src/analysis/metrics.py`, exported to `results/lambda_scaling.csv` and `results/qec_metrics_summary.json`).

![Logical Error Suppression Factor Lambda](assets/lambda_suppression.png)

## Real-Time Single-Shot (`batch=1`) & TorchScript Latency Profiling

Because real-time QEC hardware decodes syndromes one shot at a time, `src/analysis/latency.py` traces every neural decoder with `torch.jit.trace` + `torch.jit.freeze` + `optimize_for_inference` and profiles both **mean** and **p95** single-shot latency (`results/latency_profile.csv`).

![Real-Time Single-Shot Latency & TorchScript Speedup](assets/latency_comparison.png)


## Out-of-Distribution (OOD) & Biased-Noise Generalization

`scripts/run_ood_benchmark.py` trains all neural decoders at a single i.i.d. error rate ($p_{\text{train}} = 0.05$) and evaluates robustness across three shifted regimes: **noise-rate shift**, **anisotropic/biased edge noise** ($\eta = p_H / p_V$), and **spatially correlated two-qubit bursts** (`results/ood_benchmark_results.csv`).

![OOD & Biased-Noise Generalization](assets/ood_generalization.png)

```bash
# Run OOD, biased-noise & correlated-burst generalization benchmark
python scripts/run_ood_benchmark.py --distance 5 --p-train 0.05
```

## Benchmark backend and result provenance

The main benchmark defaults to the circuit-level **Stim + PyMatching** backend (`backend: stim` in the default config). It will not silently switch to the built-in NumPy/SciPy simulator. If Stim/PyMatching are unavailable, the benchmark stops with an installation error. The built-in code-capacity simulator/custom matcher is a separate, explicitly selected exploratory backend (`backend: builtin`) and its results must be labelled as such.

The standalone `cleanroom_qec_demo/` benchmark exposes circuit-level and data-only code-capacity Stim noise modes. Do not combine CSVs or plots from different backends/noise regimes as if they were one experiment. Regenerate published result artifacts after selecting the backend and recording the environment; existing checked-in plots are not evidence that a fresh run used Stim/PyMatching.

## Quickstart

```bash
git clone https://github.com/sambanarohith-rgb/neural-qec-decoder-benchmark.git
cd neural-qec-decoder-benchmark
python -m pip install -e '.[dev]'

# Run the full 3-way neural architecture ablation, Lambda fitting & TorchScript profiling
python scripts/run_benchmark.py --config configs/surface_code_default.yaml

# Run the standalone circuit-level Stim + PyMatching clean-room baseline
python cleanroom_qec_demo/benchmark.py --distances 3 5 7 --p-test 0.002 0.005 0.008 --training-mode matched --output results/cleanroom_stim_pymatching.csv

# Run the repository's unit tests
pytest -v

# Install optional dependencies for the clean-room Stim/PyMatching demo
python -m pip install -r cleanroom_qec_demo/requirements.txt
```
