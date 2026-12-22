# Clean-room Stim surface-code decoder demo

A compact reference implementation for rotated surface-code memory circuits using
public libraries and synthetic samples. It compares a small PyTorch multilayer
perceptron (MLP) with minimum-weight perfect matching (MWPM) from PyMatching.

This is an educational baseline, not a claim of state-of-the-art decoding and not
a reproduction of any institute or thesis experiment.

## Scope

- Stim-generated `surface_code:rotated_memory_z` circuits with circuit-level noise.
- Synthetic detector-event records and logical-observable labels.
- One MLP trained at a configurable physical error rate.
- MWPM built from the matching detector error model for each test noise rate.
- Multi-seed pooled logical-error estimates, 95% Wilson intervals, and measured
  inference latency per shot.
- Default code distances 3, 5, and 7; CPU execution is supported.

## Environment

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python benchmark.py
```

A quick smoke run:

```bash
python benchmark.py --distances 3 --p-test 0.005 --seeds 7 17 \
  --train-shots 512 --test-shots 256 --epochs 1 --batch-size 128 --device cpu
```

A broader run:

```bash
python benchmark.py --distances 3 5 7 --p-train 0.005 \
  --p-test 0.002 0.005 0.008 --seeds 7 17 27 37 47 \
  --train-shots 20000 --test-shots 5000 --epochs 8
```

The program prints CSV-formatted rows to standard output. Save them with:

```bash
python benchmark.py > benchmark.csv
```

## Method and interpretation

For each distance and test-noise rate, the MLP is trained separately for each
seed using `--p-train`, then evaluated on held-out samples at `--p-test`.
The default therefore measures a fixed-training-noise model under both matched
and shifted noise conditions. MWPM is constructed from the detector error model
for the test circuit, so it is noise-matched to each test condition. This is a
useful baseline comparison, but it is not a perfectly matched-information
head-to-head: MWPM receives the test noise model while the MLP does not when
`p-test` differs from `p-train`.

Errors and shots are pooled across the supplied seeds before computing the
logical error rate and 95% Wilson binomial interval. These intervals quantify
shot-level binomial uncertainty; they do not capture all training-seed or model
selection variability. Latency is averaged across seed-level wall-clock
measurements and is hardware, batch-size, and software dependent. GPU timings
include synchronization.

This is not a threshold study. It does not yet include threshold fitting,
confidence intervals over independent training replicates as a separate
hierarchical analysis, hyperparameter optimization, correlated-noise studies,
or architecture ablations. Do not interpret the small CI smoke run as evidence
of decoder quality or a performance claim. Use substantially larger shot counts,
more seeds, and documented hardware/software for serious comparisons.

## Reproducibility

- `--seeds` accepts one or more integer seeds.
- Record Python, Stim, PyMatching, PyTorch, OS, and hardware versions with results.
- Keep training and test datasets separate, and report both noise rates.

## IP and provenance

This repository component is a standalone reference implementation written from
public library interfaces and synthetic data. It contains no institute cluster
logs, private datasets, unpublished thesis results, or copied lab source code.
That statement describes the intended provenance of this demo; it is not a legal
determination that every related idea or implementation is free of institutional
IP obligations. Obtain the required institute, collaborator, and funder clearance
before publishing work related to a funded project.

## References

- Stim documentation: https://github.com/quantumlib/Stim
- PyMatching documentation: https://github.com/oscarhiggott/PyMatching
- PyTorch documentation: https://pytorch.org/docs/stable/
