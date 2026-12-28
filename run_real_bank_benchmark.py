"""CLI entrypoint for the real UCI Bank Marketing TabICLv2 vs LightGBM benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from card_fee_tabicl import (
    DEFAULT_REAL_BANK_TRAIN_SIZES,
    download_uci_bank_marketing,
    run_real_bank_benchmark,
)


def _parse_train_sizes(raw: str | None) -> tuple[int | None, ...]:
    if not raw:
        return DEFAULT_REAL_BANK_TRAIN_SIZES
    parsed: list[int | None] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token in {"full", "all", "none"}:
            parsed.append(None)
        else:
            parsed.append(int(token))
    if not parsed:
        raise ValueError("Expected at least one train size in --train-sizes.")
    return tuple(parsed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark TabICLv2 vs LightGBM on real UCI Bank Marketing data."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("sample_data/uci_bank_marketing.parquet"),
    )
    parser.add_argument("--download-only", action="store_true", help="Only download/convert Parquet")
    parser.add_argument("--overwrite-data", action="store_true", help="Re-download existing Parquet")
    parser.add_argument(
        "--train-sizes",
        type=str,
        default="400,4000,10000,full",
        help="Comma-separated stratified training sizes (e.g. 400,4000,10000,full)",
    )
    parser.add_argument("--skip-chrono-oot", action="store_true", help="Skip 2008-2010 chronological OOT split")
    parser.add_argument("--device", type=str, default=None, help="e.g. cpu, mps, cuda (default: auto)")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--kv-cache", type=str, choices=["auto", "kv", "repr", "none"], default="auto")
    parser.add_argument("--score-chunk-size", type=int, default=2000)
    parser.add_argument(
        "--tabicl-max-train-rows",
        type=int,
        default=10_000,
        help="Stratified context cap for TabICLv2 only (0 disables); LightGBM always sees full train split",
    )
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--offline", action="store_true", help="Disable Hugging Face auto-download")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/real_bank"))
    args = parser.parse_args()

    if args.overwrite_data or args.download_only:
        path = download_uci_bank_marketing(args.data_path, overwrite=args.overwrite_data)
        print(f"Prepared real banking dataset: {path}")
        if args.download_only:
            return

    out = run_real_bank_benchmark(
        data_path=args.data_path,
        output_dir=args.output_dir,
        train_sizes=_parse_train_sizes(args.train_sizes),
        include_chrono_oot=not args.skip_chrono_oot,
        seed=args.seed,
        device=args.device,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        kv_cache=args.kv_cache,
        n_jobs=args.n_jobs,
        score_chunk_size=args.score_chunk_size,
        tabicl_max_train_rows=args.tabicl_max_train_rows,
        model_path=args.model_path,
        allow_auto_download=not args.offline,
    )
    print(out["report_md"])
    print(f"Dataset: {out['data_path']}")
    print("Saved artifacts:")
    for key, path in out["artifacts"].items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
