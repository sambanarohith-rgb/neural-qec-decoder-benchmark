from __future__ import annotations

import argparse
import csv
import platform
import statistics
import sys
import time
from dataclasses import dataclass

import numpy as np
import stim
import pymatching
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_circuit(
    distance: int, rounds: int, p: float, noise_mode: str = "circuit_level"
) -> stim.Circuit:
    if noise_mode == "circuit_level":
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=rounds,
            after_clifford_depolarization=p,
            before_round_data_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
        )
    if noise_mode == "code_capacity":
        # Data-qubit depolarization only; gate, reset, and measurement noise are absent.
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=1,
            before_round_data_depolarization=p,
        )
    raise ValueError(f"Unknown noise_mode: {noise_mode}")


def sample_data(distance: int, rounds: int, p: float, shots: int, seed: int, noise_mode: str):
    circuit = make_circuit(distance, rounds, p, noise_mode)
    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots=shots, separate_observables=True)
    return detectors.astype(np.float32), observables[:, 0].astype(np.float32), circuit


class SyndromeMLP(nn.Module):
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


def fit_mlp(x, y, seed, epochs, batch_size, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SyndromeMLP(x.shape[1]).to(device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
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


def score_neural(model, x, y, device):
    tensor = torch.from_numpy(x).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        predictions = (model(tensor) >= 0).cpu().numpy().astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return Scores(int(np.count_nonzero(predictions != y)), len(y),
                  elapsed * 1e6 / max(len(y), 1))


def score_mwpm(circuit, x, y):
    matcher = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    start = time.perf_counter()
    predictions = matcher.decode_batch(x.astype(np.uint8))[:, 0]
    elapsed = time.perf_counter() - start
    return Scores(int(np.count_nonzero(predictions != y)), len(y),
                  elapsed * 1e6 / max(len(y), 1))


def wilson_interval(errors, shots, z=1.959963984540054):
    if shots <= 0:
        return float("nan"), float("nan")
    rate = errors / shots
    denominator = 1 + z * z / shots
    center = (rate + z * z / (2 * shots)) / denominator
    margin = z * np.sqrt(rate * (1 - rate) / shots + z * z / (4 * shots * shots)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def main():
    parser = argparse.ArgumentParser(
        description="Reproducible Stim/PyMatching/PyTorch surface-code decoder baseline."
    )
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--noise-mode", choices=["circuit_level", "code_capacity"], default="circuit_level",
                        help="circuit_level includes gate/reset/measurement noise; code_capacity uses data noise only.")
    parser.add_argument("--p-train", type=float, default=0.005)
    parser.add_argument("--p-test", type=float, nargs="+", default=[0.002, 0.005, 0.008])
    parser.add_argument("--training-mode", choices=["matched", "fixed"], default="matched",
                        help="matched trains at each test p; fixed always trains at --p-train.")
    parser.add_argument("--train-shots", type=int, default=20000)
    parser.add_argument("--test-shots", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27, 37, 47])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    if any(d < 3 or d % 2 == 0 for d in args.distances):
        parser.error("Surface-code distances must be odd integers >= 3.")
    if any(not 0 < p < 1 for p in [args.p_train, *args.p_test]):
        parser.error("Noise probabilities must be between 0 and 1.")
    if args.train_shots < 1 or args.test_shots < 1 or args.epochs < 1:
        parser.error("Shot counts and epochs must be positive.")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide one or more unique seeds.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")

    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    fields = [
        "row_type", "distance", "rounds", "noise_mode", "p_test", "training_mode", "decoder",
        "training_p", "seed", "errors", "shots", "logical_error_rate",
        "ci95_low_pooled", "ci95_high_pooled", "mean_seed_rate",
        "sd_seed_rate", "mean_latency_us_per_shot",
    ]
    rows = []

    print(f"# python={platform.python_version()} numpy={np.__version__} stim={stim.__version__} "
          f"pymatching={pymatching.__version__} torch={torch.__version__} "
          f"device={device} platform={platform.platform()}", file=sys.stderr)

    for distance in args.distances:
        rounds = 1 if args.noise_mode == "code_capacity" else (args.rounds or distance)
        for p_test in args.p_test:
            training_p = p_test if args.training_mode == "matched" else args.p_train
            by_decoder = {"MLP": [], "MWPM": []}
            for seed in args.seeds:
                x_train, y_train, _ = sample_data(
                    distance, rounds, training_p, args.train_shots, seed, args.noise_mode
                )
                model = fit_mlp(x_train, y_train, seed, args.epochs,
                                args.batch_size, device)
                x_test, y_test, circuit = sample_data(
                    distance, rounds, p_test, args.test_shots, seed + 100000, args.noise_mode
                )
                scores = {
                    "MLP": score_neural(model, x_test, y_test, device),
                    "MWPM": score_mwpm(circuit, x_test, y_test),
                }
                for decoder, score in scores.items():
                    by_decoder[decoder].append((seed, score))
                    rows.append({
                        "row_type": "seed", "distance": distance, "rounds": rounds,
                        "noise_mode": args.noise_mode, "p_test": p_test, "training_mode": args.training_mode,
                        "decoder": decoder,
                        "training_p": training_p if decoder == "MLP" else p_test,
                        "seed": seed, "errors": score.errors, "shots": score.shots,
                        "logical_error_rate": score.logical_error_rate,
                        "ci95_low_pooled": "", "ci95_high_pooled": "",
                        "mean_seed_rate": "", "sd_seed_rate": "",
                        "mean_latency_us_per_shot": score.latency_us_per_shot,
                    })

            for decoder, observations in by_decoder.items():
                errors = sum(score.errors for _, score in observations)
                shots = sum(score.shots for _, score in observations)
                rates = [score.logical_error_rate for _, score in observations]
                low, high = wilson_interval(errors, shots)
                rows.append({
                    "row_type": "aggregate", "distance": distance, "rounds": rounds,
                    "noise_mode": args.noise_mode, "p_test": p_test, "training_mode": args.training_mode,
                    "decoder": decoder,
                    "training_p": training_p if decoder == "MLP" else p_test,
                    "seed": "all", "errors": errors, "shots": shots,
                    "logical_error_rate": errors / shots,
                    "ci95_low_pooled": low, "ci95_high_pooled": high,
                    "mean_seed_rate": statistics.mean(rates),
                    "sd_seed_rate": statistics.stdev(rates) if len(rates) > 1 else 0.0,
                    "mean_latency_us_per_shot": statistics.mean(
                        score.latency_us_per_shot for _, score in observations
                    ),
                })

    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as handle:
            output_writer = csv.DictWriter(handle, fieldnames=fields)
            output_writer.writeheader()
            output_writer.writerows(rows)


if __name__ == "__main__":
    main()
