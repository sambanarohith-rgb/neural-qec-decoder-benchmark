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
    x = detectors.astype(np.float32)
    y = observables[:, 0].astype(np.float32)
    return x, y, circuit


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
    logical_error_rate: float
    latency_us_per_shot: float


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> SyndromeMLP:
    torch.manual_seed(seed)
    model = SyndromeMLP(x.shape[1]).to(device)
    dataset = TensorDataset(
        torch.from_numpy(x), torch.from_numpy(y)
    )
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
        logits = model(tensor)
        predictions = (logits >= 0).cpu().numpy().astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return Scores(
        logical_error_rate=float(np.mean(predictions != y)),
        latency_us_per_shot=elapsed * 1e6 / max(len(y), 1),
    )


def score_mwpm(
    circuit: stim.Circuit, x: np.ndarray, y: np.ndarray
) -> Scores:
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    start = time.perf_counter()
    predictions = matcher.decode_batch(x.astype(np.uint8))[:, 0]
    elapsed = time.perf_counter() - start
    return Scores(
        logical_error_rate=float(np.mean(predictions != y)),
        latency_us_per_shot=elapsed * 1e6 / max(len(y), 1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Small Stim/PyMatching/PyTorch surface-code decoder demo."
    )
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--p-train", type=float, default=0.005)
    parser.add_argument("--p-test", type=float, nargs="+", default=[0.002, 0.005, 0.008])
    parser.add_argument("--train-shots", type=int, default=20000)
    parser.add_argument("--test-shots", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    print("distance,p_test,decoder,logical_error_rate,latency_us_per_shot")
    for distance in args.distances:
        rounds = args.rounds or distance
        x_train, y_train, _ = sample_data(
            distance, rounds, args.p_train, args.train_shots, args.seed
        )
        model = fit_mlp(
            x_train, y_train, args.seed, args.epochs, args.batch_size, device
        )

        for index, p_test in enumerate(args.p_test):
            x_test, y_test, circuit = sample_data(
                distance, rounds, p_test, args.test_shots,
                args.seed + 1000 + index
            )
            neural = score_neural(model, x_test, y_test, device)
            mwpm = score_mwpm(circuit, x_test, y_test)
            print(
                f"{distance},{p_test},MLP,"
                f"{neural.logical_error_rate:.8f},"
                f"{neural.latency_us_per_shot:.3f}"
            )
            print(
                f"{distance},{p_test},MWPM,"
                f"{mwpm.logical_error_rate:.8f},"
                f"{mwpm.latency_us_per_shot:.3f}"
            )


if __name__ == "__main__":
    main()
