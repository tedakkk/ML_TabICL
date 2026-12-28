"""CLI entrypoint for pure-CPU (Cloudera CML 4/8 vCPU pod) latency & Peak RSS benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

from card_fee_tabicl import CpuBenchCase, run_cpu_benchmark

_DATASET_PATHS = {
    "5k": Path("sample_data/card_fee_5k.parquet"),
    "20k": Path("sample_data/card_fee_20k.parquet"),
    "100k": Path("sample_data/card_fee_100k.parquet"),
}


def _build_cases(datasets: list[str], threads: list[int], max_train_rows: int) -> tuple[CpuBenchCase, ...]:
    cases: list[CpuBenchCase] = []
    for ds in datasets:
        if ds not in _DATASET_PATHS:
            raise ValueError(f"Unknown dataset {ds!r}. Valid choices: {list(_DATASET_PATHS)}")
        path = _DATASET_PATHS[ds]
        cap = None if ds == "5k" else max_train_rows
        for idx, t in enumerate(threads):
            cases.append(CpuBenchCase(f"{ds}_tabicl_{t}t_kv", ds, path, "tabicl", t, "kv", cap))
            if idx == 0:
                cases.append(CpuBenchCase(f"{ds}_tabicl_{t}t_repr", ds, path, "tabicl", t, "repr", cap))
        for t in threads:
            cases.append(CpuBenchCase(f"{ds}_lgbm_{t}t", ds, path, "lgbm", t, "-", None))
    return tuple(cases)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate Cloudera CML pure-CPU pods (4/8 vCPU) comparing TabICLv2 vs LightGBM latency and Peak RSS."
    )
    parser.add_argument("--datasets", type=str, default="5k,20k", help="Comma-separated: 5k,20k,100k")
    parser.add_argument("--threads", type=str, default="4,8", help="Comma-separated vCPU counts (default: 4,8)")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=6000,
        help="Stratified context cap for TabICLv2 on >=20k datasets (default: 6000)",
    )
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--score-chunk-size", type=int, default=2000)
    parser.add_argument("--model-path", type=Path, default=None, help="Local TabICLv2 checkpoint path")
    parser.add_argument("--offline", action="store_true", help="Disable Hugging Face auto-download")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cpu_benchmark"))
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    threads = [int(t.strip()) for t in args.threads.split(",") if t.strip()]
    cases = _build_cases(datasets, threads, args.max_train_rows)

    out = run_cpu_benchmark(
        cases=cases,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        score_chunk_size=args.score_chunk_size,
        seed=args.seed,
        model_path=args.model_path,
        allow_auto_download=not args.offline,
    )
    print(out["report_md"])
    print("Saved artifacts:")
    for key, path in out["artifacts"].items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
