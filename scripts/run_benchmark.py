#!/usr/bin/env python3
"""Run end-to-end Logical vs. Physical Error Rate benchmark (Spatial CNN, GNN, ResMLP vs. MWPM)
with automated threshold crossing estimation (p_th), error suppression factor (Lambda) fitting,
and single-shot (batch=1) + TorchScript latency profiling.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.stim_backend import stim_available, sample_stim_syndromes, evaluate_mwpm_stim
from src.data.builtin_backend import PlanarSurfaceCode
from src.models.neural_decoder import (
    train_neural_decoder,
    evaluate_neural_decoder,
    count_parameters,
)
from src.analysis.metrics import estimate_threshold_crossings, compute_lambda_table
from src.analysis.latency import (
    export_torchscript,
    profile_single_shot_latency,
    profile_batched_latency,
)


def resolve_backend(requested: str) -> str:
    if requested == "stim":
        if not stim_available():
            raise RuntimeError("Backend 'stim' requested, but stim/pymatching are not installed.")
        return "stim"
    if requested == "builtin":
        return "builtin"
    if requested == "auto":
        if stim_available():
            return "stim"
        raise RuntimeError(
            "Backend 'auto' requires Stim and PyMatching; refusing to silently "
            "fall back to the built-in simulator. Install the project dependencies "
            "or explicitly set backend: builtin for the separate code-capacity demo."
        )
    raise ValueError(f"Unsupported backend: {requested}")


def main():
    parser = argparse.ArgumentParser(description="Neural QEC Decoder vs. MWPM Benchmark")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/surface_code_default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = resolve_backend(cfg.get("backend", "auto"))
    distances = cfg["distances"]
    p_list = cfg["physical_error_rates"]
    seed = int(cfg["seed"])

    model_types = cfg.get("model_types") or [cfg.get("model_type", "res_mlp")]
    if backend == "stim":
        model_types = [m for m in model_types if m in ("res_mlp", "conv1d")] or ["res_mlp"]

    print(
        f"[INFO] Running Neural QEC Decoder Benchmark | backend={backend} "
        f"| distances={distances} | models={model_types}"
    )

    rows = []
    latency_rows = []

    for d in distances:
        print(f"\n=== Code Distance d={d} ===")
        if backend == "stim":
            x_train, y_train = sample_stim_syndromes(
                d, float(cfg["train_error_rate"]), int(cfg["train_shots"]), seed=seed + d
            )
            code = None
        else:
            code = PlanarSurfaceCode(d)
            p_mid = float(cfg["train_error_rate"])
            n_tr = int(cfg["train_shots"])
            xs, ys = [], []
            for k, p_tr in enumerate([0.6 * p_mid, p_mid, 1.4 * p_mid]):
                xk, yk = code.sample(min(p_tr, 0.2), n_tr // 3, seed=seed + 100 * d + k)
                xs.append(xk)
                ys.append(yk)
            x_train = np.concatenate(xs, axis=0)
            y_train = np.concatenate(ys, axis=0)

        trained_models = {}
        for mtype in model_types:
            model = train_neural_decoder(
                x_train,
                y_train,
                model_type=mtype,
                hidden_dim=int(cfg.get("hidden_dim", 64)),
                distance=d,
                epochs=int(cfg.get("epochs", 8)),
                batch_size=int(cfg.get("batch_size", 256)),
                lr=float(cfg.get("learning_rate", 3e-3)),
                seed=seed + d,
            )
            trained_models[mtype] = model
            print(f"  [Trained] {mtype:14s} | params={count_parameters(model):,}")

        # Profile single-shot (batch=1) & TorchScript latency at p = train_error_rate
        p_prof = float(cfg["train_error_rate"])
        if backend == "stim":
            x_prof, y_prof = sample_stim_syndromes(d, p_prof, 300, seed=seed + 5000 + d)
            _, mwpm_prof_us = evaluate_mwpm_stim(d, p_prof, x_prof, y_prof)
        else:
            x_prof, y_prof = code.sample(p_prof, 300, seed=seed + 5000 + d)
            _, mwpm_prof_us = code.evaluate_mwpm(x_prof, y_prof)

        latency_rows.append({
            "distance": d,
            "decoder": "mwpm",
            "params": 0,
            "batched_eager_us": mwpm_prof_us,
            "batched_ts_us": mwpm_prof_us,
            "single_shot_eager_mean_us": mwpm_prof_us,
            "single_shot_eager_p95_us": mwpm_prof_us,
            "single_shot_ts_mean_us": mwpm_prof_us,
            "single_shot_ts_p95_us": mwpm_prof_us,
            "ts_speedup_single_shot": 1.0,
        })

        for mtype, model in trained_models.items():
            dev = next(model.parameters()).device
            ts_model = export_torchscript(model, input_dim=x_prof.shape[1])
            b_eager = profile_batched_latency(model, x_prof, batch_size=256, device=dev)
            b_ts = profile_batched_latency(ts_model, x_prof, batch_size=256, device=dev)
            ss_eager = profile_single_shot_latency(model, x_prof, num_shots=150, warmup=20, device=dev)
            ss_ts = profile_single_shot_latency(ts_model, x_prof, num_shots=150, warmup=20, device=dev)
            speedup = ss_eager["mean_us"] / max(ss_ts["mean_us"], 1e-9)
            print(
                f"  [Latency d={d}] {mtype:14s} | batch=1 Eager={ss_eager['mean_us']:.1f}us (p95={ss_eager['p95_us']:.1f}us) "
                f"| TS={ss_ts['mean_us']:.1f}us (p95={ss_ts['p95_us']:.1f}us, {speedup:.2f}x)"
            )
            latency_rows.append({
                "distance": d,
                "decoder": mtype,
                "params": count_parameters(model),
                "batched_eager_us": b_eager,
                "batched_ts_us": b_ts,
                "single_shot_eager_mean_us": ss_eager["mean_us"],
                "single_shot_eager_p95_us": ss_eager["p95_us"],
                "single_shot_ts_mean_us": ss_ts["mean_us"],
                "single_shot_ts_p95_us": ss_ts["p95_us"],
                "ts_speedup_single_shot": speedup,
            })

        for idx_p, p in enumerate(p_list):
            if backend == "stim":
                x_eval, y_eval = sample_stim_syndromes(
                    d, float(p), int(cfg["eval_shots"]), seed=seed + 1000 * d + idx_p
                )
                mwpm_ler, mwpm_us = evaluate_mwpm_stim(d, float(p), x_eval, y_eval)
            else:
                x_eval, y_eval = code.sample(float(p), int(cfg["eval_shots"]), seed=seed + 1000 * d + idx_p)
                mwpm_ler, mwpm_us = code.evaluate_mwpm(x_eval, y_eval)

            row = {
                "backend": backend,
                "distance": d,
                "physical_error_rate": p,
                "mwpm_ler": mwpm_ler,
                "mwpm_latency_us": mwpm_us,
            }
            summary_parts = [f"MWPM={mwpm_ler:.4f}"]
            for mtype, model in trained_models.items():
                ler, lat_us = evaluate_neural_decoder(model, x_eval, y_eval)
                row[f"{mtype}_ler"] = ler
                row[f"{mtype}_latency_us"] = lat_us
                summary_parts.append(f"{mtype}={ler:.4f}")

            print(f"  p={p:.3f} | " + " | ".join(summary_parts))
            rows.append(row)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save raw benchmark CSV
    out_csv = results_dir / "benchmark_results.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save latency profile CSV
    lat_csv = results_dir / "latency_profile.csv"
    with lat_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(latency_rows[0].keys()))
        writer.writeheader()
        writer.writerows(latency_rows)

    # Compute threshold crossings & Lambda suppression factors
    decoders = ["mwpm"] + list(model_types)
    thresholds = {dec: estimate_threshold_crossings(rows, dec) for dec in decoders}
    lambda_rows = compute_lambda_table(rows, decoders)

    lambda_csv = results_dir / "lambda_scaling.csv"
    with lambda_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["decoder", "physical_error_rate", "lambda", "r_squared"])
        writer.writeheader()
        writer.writerows(lambda_rows)

    summary_json = results_dir / "qec_metrics_summary.json"
    summary_payload = {
        "backend": backend,
        "distances": distances,
        "thresholds": thresholds,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2))

    print("\n=== Automated Threshold & Lambda Summary ===")
    for dec in decoders:
        pth = thresholds[dec]["estimated_p_th"]
        pth_str = f"{pth:.4f}" if pth is not None else "N/A (no crossing in sweep)"
        sub_lams = [r["lambda"] for r in lambda_rows if r["decoder"] == dec and r["lambda"] is not None]
        max_lam = f"{max(sub_lams):.2f}" if sub_lams else "N/A"
        print(f"  {dec:14s} | Estimated p_th = {pth_str:26s} | Peak Lambda = {max_lam}")

    style_map = {
        "mwpm": ("o-", "#111111", "MWPM (Baseline)"),
        "res_mlp": ("s--", "#d62728", "ResMLP (Flat)"),
        "spatial_cnn2d": ("^-", "#1f77b4", "Spatial 2D-CNN"),
        "gnn": ("D-", "#2ca02c", "Syndrome GNN"),
        "conv1d": ("v:", "#9467bd", "Conv1D"),
    }

    # Plot 1: Multi-panel Threshold & Architecture Ablation
    fig, axes = plt.subplots(1, len(distances), figsize=(4.8 * len(distances), 4.6), dpi=160, sharey=True)
    if len(distances) == 1:
        axes = [axes]

    for ax, d in zip(axes, distances):
        sub = [r for r in rows if r["distance"] == d]
        ps = np.array([r["physical_error_rate"] for r in sub])

        fmt, col, lbl = style_map["mwpm"]
        ax.loglog(ps, np.clip([r["mwpm_ler"] for r in sub], 5e-4, 1.0), fmt, color=col, linewidth=2.2, label=lbl)

        for mtype in model_types:
            fmt, col, lbl = style_map.get(mtype, ("x-", None, mtype))
            vals = np.clip([r[f"{mtype}_ler"] for r in sub], 5e-4, 1.0)
            ax.loglog(ps, vals, fmt, color=col, linewidth=1.9, alpha=0.9, label=lbl)

        ax.loglog(ps, ps, ":", color="gray", linewidth=1.1, label="Break-even ($p_L = p$)")
        mwpm_pth = thresholds["mwpm"]["estimated_p_th"]
        if mwpm_pth is not None:
            ax.axvline(mwpm_pth, color="#111111", linestyle="-.", alpha=0.45, linewidth=1.2)
        ax.set_title(f"Distance $d = {d}$", fontsize=12, fontweight="bold")
        ax.set_xlabel("Physical Error Rate ($p$)", fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Logical Error Rate ($p_L$)", fontsize=11)
    axes[-1].legend(fontsize=8.5, loc="lower right")
    fig.suptitle(f"Spatial Neural Decoders vs. Flat MLP & MWPM ({backend} backend)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "assets/threshold_plot.png")
    plt.close(fig)

    # Plot 2: Logical Error Suppression Factor (Lambda)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    for dec in decoders:
        sub = [r for r in lambda_rows if r["decoder"] == dec and r["lambda"] is not None]
        if not sub:
            continue
        ps = [r["physical_error_rate"] for r in sub]
        lams = [r["lambda"] for r in sub]
        fmt, col, lbl = style_map.get(dec, ("x-", None, dec))
        pth = thresholds[dec]["estimated_p_th"]
        if pth is not None:
            lbl = f"{lbl} ($p_{{th}} \approx {pth:.3f}$)"
        ax.plot(ps, lams, fmt, color=col, linewidth=2.0, markersize=6, label=lbl)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.4, label="Threshold ($\Lambda = 1$)")
    ax.set_xlabel("Physical Error Rate ($p$)", fontsize=11)
    ax.set_ylabel("Error Suppression Factor ($\Lambda$)", fontsize=11)
    ax.set_title("Logical Error Suppression Factor $\Lambda$ Across Code Distances", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "assets/lambda_suppression.png")
    plt.close(fig)

    # Plot 3: 2-Panel Latency Comparison (Left: Single-Shot batch=1 Eager vs TorchScript, Right: Batched Throughput)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=160)
    x = np.arange(len(distances))

    # Left: Single-Shot (batch=1) TorchScript vs MWPM
    width = 0.78 / len(decoders)
    for idx, dec in enumerate(decoders):
        ts_lats = [
            next(r["single_shot_ts_mean_us"] for r in latency_rows if r["distance"] == d and r["decoder"] == dec)
            for d in distances
        ]
        _, col, lbl = style_map.get(dec, ("", None, dec))
        offset = (idx - (len(decoders) - 1) / 2.0) * width
        tag = f"{lbl} (TS)" if dec != "mwpm" else lbl
        axes[0].bar(x + offset, ts_lats, width, label=tag, color=col, alpha=0.88)

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"d = {d}" for d in distances])
    axes[0].set_ylabel("Latency (µs / shot, log scale)", fontsize=10.5)
    axes[0].set_title("Real-Time Single-Shot (batch=1) Latency (TorchScript)", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    # Right: Eager vs TorchScript Speedup at batch=1
    width_m = 0.72 / len(model_types)
    for idx, mtype in enumerate(model_types):
        speedups = [
            next(r["ts_speedup_single_shot"] for r in latency_rows if r["distance"] == d and r["decoder"] == mtype)
            for d in distances
        ]
        _, col, lbl = style_map.get(mtype, ("", None, mtype))
        offset = (idx - (len(model_types) - 1) / 2.0) * width_m
        axes[1].bar(x + offset, speedups, width_m, label=lbl, color=col, alpha=0.88)

    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="1.0x (No speedup)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"d = {d}" for d in distances])
    axes[1].set_ylabel("TorchScript Speedup vs. Eager PyTorch (x)", fontsize=10.5)
    axes[1].set_title("TorchScript Single-Shot (batch=1) Speedup", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ROOT / "assets/latency_comparison.png")
    plt.close(fig)

    print(f"\n[DONE] Saved CSVs/JSON to {results_dir} and plots to assets/")


if __name__ == "__main__":
    main()
