"""Automated QEC threshold crossing estimation and logical error suppression factor (Lambda) fitting."""
from typing import Dict, List, Any, Optional, Tuple
import numpy as np


def fit_lambda_at_p(
    distances: List[int],
    lers: List[float],
    min_ler: float = 1e-6,
) -> Tuple[Optional[float], Optional[float]]:
    """Fit logical error suppression factor Lambda from p_L(d) = C * Lambda^(-(d + 1) / 2)."""
    xs, ys = [], []
    for d, ler in zip(distances, lers):
        if ler is not None and ler > min_ler:
            xs.append(0.5 * (d + 1))
            ys.append(np.log(ler))

    if len(xs) < 2:
        return None, None

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, deg=1)
    lam = float(np.exp(-slope))

    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return lam, r2


def estimate_threshold_crossings(
    rows: List[Dict[str, Any]],
    decoder_key: str,
    min_ler: float = 1e-6,
) -> Dict[str, Any]:
    """Estimate threshold p_th where p_L(d_low, p) crosses p_L(d_high, p) using log-log interpolation."""
    ler_col = f"{decoder_key}_ler"
    distances = sorted({int(r["distance"]) for r in rows})
    p_values = sorted({float(r["physical_error_rate"]) for r in rows})

    grid = {
        (int(r["distance"]), float(r["physical_error_rate"])): float(r[ler_col])
        for r in rows
        if ler_col in r
    }

    pair_crossings: Dict[str, Optional[float]] = {}
    valid_crossings: List[float] = []

    for i in range(len(distances) - 1):
        d1, d2 = distances[i], distances[i + 1]
        pair_label = f"d{d1}_vs_d{d2}"
        crossing = None
        log_ratios = []
        ps_valid = []
        for p in p_values:
            if (d1, p) in grid and (d2, p) in grid and p > 0.0:
                l1, l2 = grid[(d1, p)], grid[(d2, p)]
                if l1 > min_ler and l2 > min_ler:
                    ps_valid.append(p)
                    log_ratios.append(float(np.log(l2 / l1)))

        for j in range(len(ps_valid) - 1):
            if log_ratios[j] <= 0.0 and log_ratios[j + 1] > 0.0:
                lp0, lp1 = np.log(ps_valid[j]), np.log(ps_valid[j + 1])
                r0, r1 = log_ratios[j], log_ratios[j + 1]
                frac = -r0 / (r1 - r0) if (r1 - r0) > 1e-12 else 0.5
                crossing = float(np.exp(lp0 + frac * (lp1 - lp0)))
                break

        pair_crossings[pair_label] = crossing
        if crossing is not None:
            valid_crossings.append(crossing)

    mean_pth = float(np.mean(valid_crossings)) if valid_crossings else None
    return {
        "decoder": decoder_key,
        "estimated_p_th": mean_pth,
        "pair_crossings": pair_crossings,
    }


def compute_lambda_table(
    rows: List[Dict[str, Any]],
    decoders: List[str],
) -> List[Dict[str, Any]]:
    """Compute Lambda(p) and R^2 for every (decoder, physical_error_rate)."""
    distances = sorted({int(r["distance"]) for r in rows})
    p_values = sorted({float(r["physical_error_rate"]) for r in rows})

    out: List[Dict[str, Any]] = []
    for dec in decoders:
        ler_col = f"{dec}_ler"
        for p in p_values:
            lers = []
            ds = []
            for d in distances:
                matches = [
                    r[ler_col]
                    for r in rows
                    if int(r["distance"]) == d
                    and abs(float(r["physical_error_rate"]) - p) < 1e-12
                    and ler_col in r
                ]
                if matches:
                    ds.append(d)
                    lers.append(float(matches[0]))
            lam, r2 = fit_lambda_at_p(ds, lers)
            out.append({
                "decoder": dec,
                "physical_error_rate": p,
                "lambda": lam,
                "r_squared": r2,
            })
    return out
