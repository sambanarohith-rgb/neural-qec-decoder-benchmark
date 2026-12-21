# Contributing

1. Create a Python 3.10+ virtual environment.
2. Install the base and development dependencies:
   `python -m pip install -e '.[dev]'`
3. Run the test suite with `pytest -v`.
4. For circuit-level experiments, install the optional Stim extras:
   `python -m pip install -e '.[stim]'`.

Please include the configuration, random seeds, code distance, physical error
rate, shot/sample count, and hardware/software environment when reporting
benchmark results. Keep generated results reproducible and distinguish
simulated measurements from analytical estimates.
