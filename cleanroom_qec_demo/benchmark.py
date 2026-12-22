from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import stim
import pymatching
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_circuit(distance: int, rounds: int, p: float) -> stim.Circuit:
    """Build a public Stim rotated-memory-Z circuit with circuit-level noise."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
    )


def sample_data(
    distance: int, rounds: int, p: float, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray, stim.Circuit]:
    circuit = make_circuit(distance, rounds, p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(
        shots=shots, separate_observables=True
    )
    return detectors.astype(np.float32), observables[:, 0].astype(np.float32), circuit


class SyndromeMLP(nn.Module):
    """Small baseline mapping a flattened detector record to a logical bit."""

    def __init__(self, n_detectors: int, width: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_detectors, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class Scores:
    errors: int
    shots: int
    latency_us_per_shot: float

    @property
    def logical_error_rate(self) -> float:
        return self.errors / self.shots if self.shots else 0.0


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> SyndromeMLP:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SyndromeMLP(x.shape[1]).to(device)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model.eval()


def score_neural(
    model: SyndromeMLP, x: np.ndarray, y: np.ndarray, device: torch.device
) -> Scores:
    tensor = torch.from_numpy(x).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        predictions = (model(tensor) >= 0).cpu().numpy().astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return Scores(
        errors=int(np.count_nonzero(predictions != y)),
        shots=len(y),
        latency_us_per_shot=elapsed * 1e6 / max(len(y), 1),
    )


def score_mwpm(circuit: stim.Circuit, x: np.ndarray, y: np.ndarray) -> Scores:
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    start = time.perf_counter()
    predictions = matcher.decode_batch(x.astype(np.uint8))[:, 0]
    elapsed = time.perf_counter() - start
    return Scores(
        errors=int(np.count_nonzero(predictions != y)),
        shots=len(y),
        latency_us_per_shot=elapsed * 1e6 / max(len(y), 1),
    )


def wilson_interval(errors: int, shots: int, z: float = 1.959963984540054):
    """95% Wilson score interval for a binomial logical-error estimate."""
    if shots <= 0:
        return float("nan"), float("nan")
    rate = errors / shots
    denominator = 1 + z * z / shots
    center = (rate + z * z / (2 * shots)) / denominator
    margin = (
        z
        * np.sqrt(rate * (1 - rate) / shots + z * z / (4 * shots * shots))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed Stim/PyMatching/PyTorch surface-code decoder baseline."
    )
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--p-train", type=float, default=0.005)
    parser.add_argument("--p-test", type=float, nargs="+", default=[0.002, 0.005, 0.008])
    parser.add_argument("--train-shots", type=int, default=20000)
    parser.add_argument("--test-shots", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if any(d < 3 or d % 2 == 0 for d in args.distances):
        raise SystemExit("Surface-code distances must be odd integers >= 3.")
    if any(not 0 < p < 1 for p in [args.p_train, *args.p_test]):
        raise SystemExit("Noise probabilities must be between 0 and 1.")
    if args.train_shots < 1 or args.test_shots < 1 or args.epochs < 1:
        raise SystemExit("Shot counts and epochs must be positive.")
    if not args.seeds:
        raise SystemExit("Provide at least one seed.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")

    device = torch.device(
        "cuda"
        if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        )
        else "cpu"
    )

    print(
        "distance,p_test,decoder,training_p,errors,shots,logical_error_rate,"
        "ci95_low,ci95_high,mean_latency_us_per_shot,seeds"
    )
    for distance in args.distances:
        rounds = args.rounds or distance
        for p_test in args.p_test:
            totals = {
                "MLP": {"errors": 0, "shots": 0, "latencies": []},
                "MWPM": {"errors": 0, "shots": 0, "latencies": []},
            }
            for seed in args.seeds:
                x_train, y_train, _ = sample_data(
                    distance, rounds, args.p_train, args.train_shots, seed
                )
                model = fit_mlp(
                    x_train, y_train, seed, args.epochs, args.batch_size, device
                )
                x_test, y_test, circuit = sample_data(
                    distance, rounds, p_test, args.test_shots, seed + 1000
                )
                scores = {
                    "MLP": score_neural(model, x_test, y_test, device),
                    "MWPM": score_mwpm(circuit, x_test, y_test),
                }
                for name, score in scores.items():
                    totals[name]["errors"] += score.errors
                    totals[name]["shots"] += score.shots
                    totals[name]["latencies"].append(score.latency_us_per_shot)

            for name, values in totals.items():
                errors, shots = values["errors"], values["shots"]
                rate = errors / shots
                low, high = wilson_interval(errors, shots)
                mean_latency = float(np.mean(values["latencies"]))
                training_p = args.p_train if name == "MLP" else p_test
                print(
                    f"{distance},{p_test},{name},{training_p:.8g},{errors},{shots},"
                    f"{rate:.8f},{low:.8f},{high:.8f},{mean_latency:.3f},"
                    f"{len(args.seeds)}"
                )


if __name__ == "__main__":
    main()
