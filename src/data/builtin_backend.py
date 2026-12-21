"""Exact code-capacity planar surface code simulator & MWPM baseline (NumPy/SciPy).

Supports:
- i.i.d. bit-flip (X) noise: sample(p, num_shots)
- Anisotropic / biased edge noise: sample_biased(p_mean, bias_ratio, num_shots)
- Spatially correlated two-qubit burst noise: sample_correlated(p_base, p_corr, num_shots)
"""
from typing import Tuple
import time
import numpy as np
from scipy.optimize import linear_sum_assignment


class PlanarSurfaceCode:
    """Planar surface code of distance d (X-error / Z-stabilizer sector).

    Data qubits lie on horizontal edges (d x d grid -> d^2 qubits) and
    vertical edges ((d-1) x (d-1) grid -> (d-1)^2 qubits).
    Total data qubits: n = d^2 + (d-1)^2.
    Z-stabilizers (plaquettes): m = (d - 1) * d, with rough (open) boundaries
    at the top (r = 0) and bottom (r = d - 1) horizontal edge rows.
    Logical Z operator: top row (r = 0) of d horizontal edges.
    """

    def __init__(self, distance: int):
        if distance < 3 or distance % 2 == 0:
            raise ValueError("Distance must be an odd integer >= 3.")
        self.d = distance
        self.n_h = distance * distance
        self.n_v = (distance - 1) * (distance - 1)
        self.n_data = self.n_h + self.n_v
        self.n_stabs = (distance - 1) * distance
        self.H, self.logical_z, self.stab_coords = self._build_code()

    def _h_idx(self, r: int, c: int) -> int:
        return r * self.d + c

    def _v_idx(self, r: int, c: int) -> int:
        return self.n_h + r * (self.d - 1) + c

    def _build_code(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.d
        H = np.zeros((self.n_stabs, self.n_data), dtype=np.uint8)
        coords = np.zeros((self.n_stabs, 2), dtype=np.int32)
        idx = 0
        for r in range(d - 1):
            for c in range(d):
                H[idx, self._h_idx(r, c)] = 1
                H[idx, self._h_idx(r + 1, c)] = 1
                if c > 0:
                    H[idx, self._v_idx(r, c - 1)] = 1
                if c < d - 1:
                    H[idx, self._v_idx(r, c)] = 1
                coords[idx] = [r, c]
                idx += 1

        logical_z = np.zeros(self.n_data, dtype=np.uint8)
        for c in range(d):
            logical_z[self._h_idx(0, c)] = 1

        return H, logical_z, coords

    def _errors_to_syndromes(self, errors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        syndromes = (errors @ self.H.T) & 1
        logical_flips = (errors @ self.logical_z) & 1
        return syndromes.astype(np.float32), logical_flips.astype(np.int64)

    def sample(self, p: float, num_shots: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """Sample i.i.d. bit-flip errors with uniform probability p."""
        rng = np.random.default_rng(seed)
        errors = (rng.random((num_shots, self.n_data)) < p).astype(np.uint8)
        return self._errors_to_syndromes(errors)

    def sample_biased(
        self,
        p_mean: float,
        bias_ratio: float,
        num_shots: int,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample anisotropic / biased noise where horizontal edges have error rate p_H
        and vertical edges have error rate p_V, with p_H / p_V = bias_ratio and
        (n_h * p_H + n_v * p_V) / n_data = p_mean.
        """
        if bias_ratio <= 0.0:
            raise ValueError("bias_ratio must be > 0")
        denom = self.n_h * bias_ratio + self.n_v
        p_v = np.clip((p_mean * self.n_data) / denom, 0.0, 0.5)
        p_h = np.clip(p_v * bias_ratio, 0.0, 0.5)

        probs = np.empty(self.n_data, dtype=np.float64)
        probs[: self.n_h] = p_h
        probs[self.n_h :] = p_v

        rng = np.random.default_rng(seed)
        errors = (rng.random((num_shots, self.n_data)) < probs[None, :]).astype(np.uint8)
        return self._errors_to_syndromes(errors)

    def sample_correlated(
        self,
        p_base: float,
        p_corr: float,
        num_shots: int,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample i.i.d. errors (p_base) plus correlated adjacent two-qubit error bursts (p_corr)
        on neighboring horizontal data qubits along the same column.
        """
        rng = np.random.default_rng(seed)
        errors = (rng.random((num_shots, self.n_data)) < p_base).astype(np.uint8)
        if p_corr > 0.0:
            for r in range(self.d - 1):
                for c in range(self.d):
                    burst = (rng.random(num_shots) < p_corr).astype(np.uint8)
                    q1 = self._h_idx(r, c)
                    q2 = self._h_idx(r + 1, c)
                    errors[:, q1] ^= burst
                    errors[:, q2] ^= burst
        return self._errors_to_syndromes(errors)

    def decode_mwpm_single(self, syndrome: np.ndarray) -> int:
        defects = np.flatnonzero(syndrome > 0.5)
        k = len(defects)
        if k == 0:
            return 0

        d = self.d
        coords = self.stab_coords[defects]
        top_dist = coords[:, 0] + 1
        bot_dist = (d - 1) - coords[:, 0]
        bnd_dist = np.minimum(top_dist, bot_dist)
        match_top = top_dist <= bot_dist

        size = 2 * k
        BIG = 10_000
        cost = np.full((size, size), BIG, dtype=np.int32)
        for i in range(k):
            for j in range(k):
                if i != j:
                    dist = abs(int(coords[i, 0]) - int(coords[j, 0])) + abs(
                        int(coords[i, 1]) - int(coords[j, 1])
                    )
                    cost[i, j] = dist
            cost[i, k + i] = int(bnd_dist[i])
            cost[k + i, i] = int(bnd_dist[i])
        cost[k:, k:] = 0

        _, col_ind = linear_sum_assignment(cost)

        top_crossings = 0
        for i in range(k):
            partner = col_ind[i]
            if partner >= k and match_top[i]:
                top_crossings += 1
        return top_crossings & 1

    def evaluate_mwpm(self, syndromes: np.ndarray, logical_flips: np.ndarray) -> Tuple[float, float]:
        t0 = time.perf_counter()
        preds = np.array([self.decode_mwpm_single(s) for s in syndromes], dtype=np.int64)
        elapsed = time.perf_counter() - t0
        ler = float(np.mean(preds != logical_flips))
        latency_us = (elapsed / max(len(logical_flips), 1)) * 1e6
        return ler, latency_us
