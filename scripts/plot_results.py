#!/usr/bin/env python3
"""Plot empirical SMAUG measurements. This script does not draw conclusions."""

import json
import sys
from collections import defaultdict
from pathlib import Path


def load_records(path: Path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        return data.get("records", [])
    return [row for row in data if row.get("status", "ok") == "ok" and row.get("sample_count", 0)]


def save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path)
    fig.clf()


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: plot_results.py results.json output_dir", file=sys.stderr)
        return 2
    records = load_records(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; no figures were written", file=sys.stderr)
        return 0

    latency = [r for r in records if r["operation"] == "kem_keygen" and r["timing_scope"] == "end_to_end_warm"]
    if latency:
        fig, ax = plt.subplots(figsize=(10, 4))
        labels = [f"{r['backend']}\nL{r['security_level']}" for r in latency]
        ax.bar(labels, [r["mean_latency_ns"] / 1e6 for r in latency])
        ax.set_ylabel("mean latency (ms)")
        ax.set_title("Scalar KEM key generation")
        save(fig, out / "latency_by_backend.png")
        plt.close(fig)

    batches = [r for r in records if r["operation"] == "kem_keygen_batch" and r["timing_scope"] == "end_to_end_warm" and r["security_level"] == 1]
    if batches:
        fig, ax = plt.subplots(figsize=(8, 4))
        for backend in sorted({r["backend"] for r in batches}):
            rows = sorted((r for r in batches if r["backend"] == backend), key=lambda r: r["batch_size"])
            ax.plot([r["batch_size"] for r in rows], [r["throughput_ops_per_sec"] for r in rows], marker="o", label=backend)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch size")
        ax.set_ylabel("throughput (ops/s)")
        ax.legend()
        ax.set_title("Batch key generation throughput")
        save(fig, out / "throughput_vs_batch.png")
        plt.close(fig)
        cpu = {(r["batch_size"]): r["mean_latency_ns"] for r in batches if r["backend"] == "cpu-sparse"}
        gpu = {(r["batch_size"]): r["mean_latency_ns"] for r in batches if r["backend"] == "cuda-sparse"}
        common = sorted(set(cpu) & set(gpu))
        if common:
            fig, ax = plt.subplots(figsize=(8, 4))
            speedup = [cpu[size] / gpu[size] for size in common]
            ax.plot(common, speedup, marker="o")
            ax.axhline(1.0, color="gray", linestyle="--")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("batch size")
            ax.set_ylabel("cpu-sparse time / cuda-sparse time")
            ax.set_title("Sparse key-generation speedup")
            save(fig, out / "speedup_vs_batch.png")
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(common, [gpu[size] / 1e6 for size in common], marker="o", label="cuda-sparse")
            ax.plot(common, [cpu[size] / 1e6 for size in common], marker="o", label="cpu-sparse")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("batch size")
            ax.set_ylabel("mean batch completion (ms)")
            ax.legend()
            ax.set_title("Batch completion, equivalent sparse workloads")
            save(fig, out / "dense_sparse_or_break_even.png")
            plt.close(fig)

    e2e = [r for r in records if r["timing_scope"] == "end_to_end_warm" and r["operation"] == "matrix_vector"]
    kernel = [r for r in records if r["timing_scope"] == "kernel_only" and r["operation"] == "matrix_vector"]
    if e2e and kernel:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([r["backend"] + " e2e" for r in e2e], [r["mean_latency_ns"] / 1e6 for r in e2e])
        ax.bar([r["backend"] + " kernel" for r in kernel], [r["mean_latency_ns"] / 1e6 for r in kernel])
        ax.set_ylabel("mean latency (ms)")
        ax.set_title("Matrix-vector kernel time and end-to-end time")
        save(fig, out / "kernel_vs_end_to_end.png")
        plt.close(fig)

    transfers = [r for r in records if r["operation"] == "matrix_vector" and r["timing_scope"] in {"h2d_transfer", "d2h_transfer", "kernel_only"}]
    if transfers:
        fig, ax = plt.subplots(figsize=(8, 4))
        grouped = defaultdict(float)
        for row in transfers:
            grouped[(row["backend"], row["timing_scope"])] += row["mean_latency_ns"] / 1e6
        labels = sorted({key[0] for key in grouped})
        for scope in ("kernel_only", "h2d_transfer", "d2h_transfer"):
            ax.plot(labels, [grouped.get((label, scope), 0) for label in labels], marker="o", label=scope)
        ax.legend()
        ax.set_ylabel("mean time (ms)")
        ax.set_title("GPU transfer overhead versus kernel time")
        save(fig, out / "transfer_overhead.png")
        plt.close(fig)

    print(f"processed {len(records)} successful summary rows into {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
