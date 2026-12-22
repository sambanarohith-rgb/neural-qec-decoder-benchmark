# Clean-room Stim surface-code decoder demo

A compact, independently written reference implementation for experimenting with
rotated surface-code memory circuits using public libraries and synthetic samples.
It compares a small PyTorch multilayer perceptron (MLP) with minimum-weight
perfect matching (MWPM) from PyMatching.

This is an educational baseline, not a claim of state-of-the-art decoding and not
a reproduction of any institute or thesis experiment.

## Scope

- Stim-generated \`surface_code:rotated_memory_z\` circuits with circuit-level noise.
- Synthetic detector-event records and logical-observable labels.
- One MLP trained at a configurable physical error rate.
- MWPM built from the matching detector error model for each test noise rate.
- Logical error rate and measured inference latency per shot.
- Default code distances 3 and 5; CPU execution is supported.

## Environment

Python 3.10 or newer is recommended.

\`\`\`bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
\`\`\`

## Run

\`\`\`bash
python benchmark.py
\`\`\`

A small smoke run:

\`\`\`bash
python benchmark.py --distances 3 --train-shots 2000 --test-shots 1000 --epochs 2
\`\`\`

A larger run:

\`\`\`bash
python benchmark.py --distances 3 5 --train-shots 20000 --test-shots 5000 --epochs 8
\`\`\`

The program prints CSV-formatted rows to standard output. Save them with:

\`\`\`bash
python benchmark.py > benchmark.csv
\`\`\`

## Method and limitations

The neural model receives the flattened detector-event vector and predicts the
single logical observable bit. It is deliberately a simple baseline. The MLP is
trained at \`--p-train\` and evaluated at each value in \`--p-test\`; this makes
noise-rate shift visible, but does not constitute a full threshold study.

The MLP and MWPM are evaluated on the same held-out detector records for each
(distance, test-noise) pair. The MWPM decoder is constructed from the detector
error model corresponding to that test circuit. Latency is a simple wall-clock
measurement on the current machine; repeat runs and report hardware/software
details before making performance claims. GPU timings include synchronization.

This baseline does not yet include confidence intervals, hyperparameter
optimization, correlated-noise studies, threshold fitting, or architecture
ablations. Logical error estimates from small shot counts can have substantial
statistical uncertainty.

## Reproducibility

- Set \`--seed\` to control Stim sampling and PyTorch initialization.
- Record Python, Stim, PyMatching, PyTorch, OS, and hardware versions with results.
- Increase shot counts and repeat across multiple seeds for publishable estimates.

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
