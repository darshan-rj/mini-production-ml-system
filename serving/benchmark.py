"""Empirical latency and batch-throughput profiler."""

import argparse
import time
import numpy as np
from fastapi.testclient import TestClient
from tqdm import tqdm

from serving.app import app, run_batch_cli


SAMPLE_PAYLOAD: dict[str, str | float] = {
    "transaction_id": "TXN_BENCH_001",
    "Time": 86400.0,
    "Amount": 129.50,
    **{f"V{i}": 0.0 for i in range(1, 29)},
}


def benchmark_api(
    n_requests: int = 300,
    warmup: int = 20,
) -> dict[str, float | int]:
    """Measure API latency percentiles and approximate request throughput.

    Args:
        n_requests: Number of measured prediction requests.
        warmup: Number of unmeasured requests sent before sampling.

    Returns:
        Request count and measured latency/throughput statistics.
    """
    with TestClient(app) as client:
        for _ in tqdm(range(warmup), desc="Benchmark warm-up", unit="request", leave=False):
            res = client.post("/predict", json=SAMPLE_PAYLOAD)
            assert res.status_code == 200

        latencies_ms = []
        for i in tqdm(range(n_requests), desc="API benchmark", unit="request"):
            payload = {**SAMPLE_PAYLOAD, "transaction_id": f"TXN_BENCH_{i:06d}"}
            t0 = time.perf_counter()
            res = client.post("/predict", json=payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status_code == 200, f"Unexpected status {res.status_code}: {res.text}"
            latencies_ms.append(dt_ms)

    arr = np.asarray(latencies_ms, dtype=float)
    summary = {
        "n_requests": n_requests,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "rps": round(n_requests / (np.sum(arr) / 1000.0), 1),
    }
    print(f"API Latency Benchmark ({n_requests} reqs): {summary}")
    return summary


def benchmark_batch(
    input_csv: str = "data/creditcard.csv",
    output_csv: str = "data/batch_preds.csv",
) -> dict[str, float | int]:
    """Measure end-to-end batch scoring throughput for a CSV file.

    Args:
        input_csv: Input transaction CSV.
        output_csv: Destination for batch prediction results.

    Returns:
        Number of rows processed, elapsed time, and records per second.
    """
    n_rows = sum(1 for _ in open(input_csv, "r", encoding="utf-8")) - 1
    t0 = time.perf_counter()
    run_batch_cli(input_csv, output_csv)
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "rows": n_rows,
        "elapsed_sec": round(elapsed_s, 3),
        "throughput_rec_per_sec": round(n_rows / elapsed_s, 1),
    }
    print(f"Batch Throughput Benchmark: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--skip-batch", action="store_true")
    args = parser.parse_args()
    benchmark_api(n_requests=args.requests)
    if not args.skip_batch:
        benchmark_batch()