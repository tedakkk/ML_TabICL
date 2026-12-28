"""CLI entrypoint to generate multi-scale sample data and compare TabICLv2 vs LightGBM."""

from __future__ import annotations

import argparse
from pathlib import Path

from card_fee_tabicl import (
    DEFAULT_SCALE_SPECS,
    ScaleSpec,
    generate_sample_datasets,
    run_scale_comparison,
)


def _select_scales(raw: str | None) -> tuple[ScaleSpec, ...]:
    if not raw:
        return DEFAULT_SCALE_SPECS
    by_name = {spec.name: spec for spec in DEFAULT_SCALE_SPECS}
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown scale(s): {unknown}. Valid choices: {list(by_name)}")
    return tuple(by_name[name] for name in names)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-scale card-fee datasets and compare TabICLv2 vs LightGBM."
    )
    parser.add_argument("--sample-dir", type=Path, default=Path("sample_data"))
    parser.add_argument(
        "--scales",
        type=str,
        default=None,
        help="Comma-separated subset of: 500,5k,20k,100k (default: all)",
    )
    parser.add_argument("--generate-only", action="store_true", help="Only write sample datasets")
    parser.add_argument("--overwrite-samples", action="store_true", help="Regenerate existing sample files")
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
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/scale_comparison"))
    args = parser.parse_args()

    scales = _select_scales(args.scales)
    if args.generate_only:
        files = generate_sample_datasets(
            sample_dir=args.sample_dir,
            scales=scales,
            seed=args.seed,
            overwrite=args.overwrite_samples,
        )
        print("Generated sample datasets:")
        for name, path in files.items():
            print(f"  - {name}: {path}")
        return

    out = run_scale_comparison(
        sample_dir=args.sample_dir,
        output_dir=args.output_dir,
        scales=scales,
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
        overwrite_samples=args.overwrite_samples,
    )
    print(out["report_md"])
    print("Sample datasets:")
    for name, path in out["sample_files"].items():
        print(f"  - {name}: {path}")
    print("Saved artifacts:")
    for key, path in out["artifacts"].items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
