#!/usr/bin/env python3
"""Out-of-Distribution (OOD) & Biased-Noise Generalization Benchmark.

Trains neural decoders at a SINGLE i.i.d. physical error rate (p_train = 0.05),
then stress-tests them against unweighted MWPM under three OOD regimes:
  1. Noise-Rate Shift (i.i.d. p swept from 0.01 to 0.12)
  2. Anisotropic / Biased Edge Noise (p_H / p_V swept from 1x to 10x at fixed mean p=0.05)
  3. Spatially Correlated Two-Qubit Burst Noise (p_corr swept from 0.0 to 0.04 at p_base=0.03)
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.builtin_backend import PlanarSurfaceCode
from src.models.neural_decoder import train_neural_decoder, evaluate_neural_decoder


def main():
    parser = argparse.ArgumentParser(description="OOD & Biased-Noise Generalization Benchmark")
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--p-train", type=float, default=0.05)
    parser.add_argument("--train-shots", type=int, default=5000)
    parser.add_argument("--eval-shots", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    d = args.distance
    code = PlanarSurfaceCode(d)
    model_types = ["res_mlp", "spatial_cnn2d", "gnn"]

    print(f"[INFO] OOD & Biased-Noise Benchmark | d={d} | single-point p_train={args.p_train}")
    x_tr, y_tr = code.sample(args.p_train, args.train_shots, seed=args.seed)

    models = {}
    for mtype in model_types:
        models[mtype] = train_neural_decoder(
            x_tr, y_tr,
            model_type=mtype,
            hidden_dim=64,
            distance=d,
            epochs=args.epochs,
            batch_size=256,
            lr=3e-3,
            seed=args.seed,
        )

    rows = []

    def eval_suite(regime: str, param_name: str, param_val: float, x_ev: np.ndarray, y_ev: np.ndarray):
        mwpm_ler, _ = code.evaluate_mwpm(x_ev, y_ev)
        row = {
            "distance": d,
            "regime": regime,
            "param_name": param_name,
            "param_value": param_val,
            "mwpm_ler": mwpm_ler,
        }
        parts = [f"MWPM={mwpm_ler:.4f}"]
        for mtype, model in models.items():
            ler, _ = evaluate_neural_decoder(model, x_ev, y_ev)
            row[f"{mtype}_ler"] = ler
            parts.append(f"{mtype}={ler:.4f}")
        print(f"  [{regime:14s}] {param_name}={param_val:<5.3g} | " + " | ".join(parts))
        rows.append(row)

    # Regime 1: OOD Noise-Rate Shift
    print("\n--- Regime 1: OOD Noise-Rate Shift (trained only at p=0.05) ---")
    for idx, p in enumerate([0.01, 0.02, 0.05, 0.08, 0.12]):
        x_ev, y_ev = code.sample(p, args.eval_shots, seed=args.seed + 100 + idx)
        eval_suite("ood_p_shift", "p", p, x_ev, y_ev)

    # Regime 2: Biased / Anisotropic Edge Noise
    print("\n--- Regime 2: Biased / Anisotropic Edge Noise (fixed mean p=0.05) ---")
    for idx, eta in enumerate([1.0, 2.0, 5.0, 10.0]):
        x_ev, y_ev = code.sample_biased(args.p_train, eta, args.eval_shots, seed=args.seed + 200 + idx)
        eval_suite("biased_noise", "bias_ratio", eta, x_ev, y_ev)

    # Regime 3: Correlated Two-Qubit Burst Noise
    print("\n--- Regime 3: Correlated Two-Qubit Burst Noise (p_base=0.03) ---")
    for idx, p_corr in enumerate([0.0, 0.01, 0.02, 0.04]):
        x_ev, y_ev = code.sample_correlated(0.03, p_corr, args.eval_shots, seed=args.seed + 300 + idx)
        eval_suite("correlated", "p_corr", p_corr, x_ev, y_ev)

    out_csv = ROOT / "results/ood_benchmark_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 3-Panel OOD Generalization Plot
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=160)
    style_map = {
        "mwpm": ("o-", "#111111", "MWPM (Unweighted)"),
        "res_mlp": ("s--", "#d62728", "ResMLP (Flat)"),
        "spatial_cnn2d": ("^-", "#1f77b4", "Spatial 2D-CNN"),
        "gnn": ("D-", "#2ca02c", "Syndrome GNN"),
    }
    panel_specs = [
        ("ood_p_shift", "Physical Error Rate $p$", "OOD Noise-Rate Shift ($p_{train}=0.05$)"),
        ("biased_noise", r"Edge Bias Ratio $\eta = p_H / p_V$", r"Biased / Anisotropic Noise ($\bar{p}=0.05$)"),
        ("correlated", "Correlated Burst Prob. $p_{corr}$", "Correlated 2-Qubit Bursts ($p_{base}=0.03$)"),
    ]

    for ax, (reg, xlabel, title) in zip(axes, panel_specs):
        sub = [r for r in rows if r["regime"] == reg]
        xs = [r["param_value"] for r in sub]
        for dec in ["mwpm"] + model_types:
            fmt, col, lbl = style_map[dec]
            ys = [r[f"{dec}_ler"] for r in sub]
            ax.plot(xs, ys, fmt, color=col, linewidth=2.0, markersize=6, label=lbl)
        if reg == "ood_p_shift":
            ax.axvline(args.p_train, color="gray", linestyle=":", linewidth=1.3, label="$p_{train}$")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Logical Error Rate ($p_L$)", fontsize=10.5)
    axes[-1].legend(fontsize=8.5, loc="best")
    fig.suptitle(f"Out-of-Distribution & Biased-Noise Generalization (Surface Code $d={d}$)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "assets/ood_generalization.png")
    plt.close(fig)

    print(f"\n[DONE] Saved OOD CSV to {out_csv} and plot to assets/ood_generalization.png")


if __name__ == "__main__":
    main()
