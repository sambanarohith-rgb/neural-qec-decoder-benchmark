"""Circuit-level rotated surface code syndrome sampler using Stim & PyMatching."""
from typing import Tuple
import time
import numpy as np


def stim_available() -> bool:
    try:
        import stim  # noqa: F401
        import pymatching  # noqa: F401
        return True
    except ImportError:
        return False


def build_rotated_surface_circuit(distance: int, rounds: int, p: float):
    import stim
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
    )


def sample_stim_syndromes(
    distance: int,
    p: float,
    num_shots: int,
    seed: int = 42,
    rounds: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rounds = rounds or distance
    circuit = build_rotated_surface_circuit(distance, rounds, p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=num_shots, separate_observables=True)
    return dets.astype(np.float32), obs[:, 0].astype(np.int64)


def evaluate_mwpm_stim(
    distance: int,
    p: float,
    dets: np.ndarray,
    obs: np.ndarray,
    rounds: int | None = None,
) -> Tuple[float, float]:
    import pymatching
    rounds = rounds or distance
    circuit = build_rotated_surface_circuit(distance, rounds, p)
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    t0 = time.perf_counter()
    preds = matcher.decode_batch(dets.astype(np.uint8))[:, 0]
    elapsed = time.perf_counter() - t0

    ler = float(np.mean(preds != obs))
    latency_us = (elapsed / max(len(obs), 1)) * 1e6
    return ler, latency_us
