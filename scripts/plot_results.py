#!/usr/bin/env python3
"""Aggregate raw benchmark JSON into CSV summaries and figures."""

import json
import sys
from pathlib import Path


def load_records(path: Path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        return data.get("records", [])
    return data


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
        print("matplotlib is not installed; wrote no figures", file=sys.stderr)
        return 0

    def series(operation, scope):
        rows = [r for r in records if r.get("operation") == operation and r.get("timing_scope") == scope]
        return rows

    latency = series("kem_keygen", "end_to_end_warm")
    if latency:
        labels = [f"{r['backend']}\nL{r['security_level']}" for r in latency]
        values = [r["mean_latency_ns"] / 1e6 for r in latency]
        plt.figure(figsize=(10, 4))
        plt.bar(labels, values)
        plt.ylabel("mean latency (ms)")
        plt.title("KEM key generation latency")
        plt.tight_layout()
        plt.savefig(out / "latency_by_backend.png")
        plt.close()

    batch = [r for r in records if r.get("operation") == "kem_keygen_batch"]
    if batch:
        plt.figure(figsize=(8, 4))
        for backend in sorted({r["backend"] for r in batch}):
            rows = [r for r in batch if r["backend"] == backend and r["security_level"] == 1]
            rows.sort(key=lambda r: r["batch_size"])
            plt.plot([r["batch_size"] for r in rows], [r["throughput_ops_per_sec"] for r in rows], marker="o", label=backend)
        plt.xscale("log", base=2)
        plt.xlabel("batch size")
        plt.ylabel("throughput (ops/s)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "throughput_vs_batch.png")
        plt.close()
    print(f"processed {len(records)} records into {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
