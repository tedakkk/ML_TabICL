"""CLI entrypoint for the TabICLv2 card annual fee OOT sample experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from card_fee_tabicl import run_oot_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TabICLv2 vs LightGBM/HistGBDT on synthetic cohorts or PySpark Parquet/CSV exports."
    )
    parser.add_argument("--input-path", type=Path, default=None, help="Parquet/CSV file or directory from PySpark")
    parser.add_argument("--n-train", type=int, default=2400)
    parser.add_argument("--n-oot", type=int, default=2400)
    parser.add_argument("--device", type=str, default=None, help="e.g. cpu, mps, cuda (default: auto)")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--kv-cache",
        type=str,
        choices=["auto", "kv", "repr", "none"],
        default="auto",
        help="KV cache mode for repeated/chunked CPU inference",
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU threads (default: detect CML/cgroup quota)")
    parser.add_argument("--model-path", type=Path, default=None, help="Local TabICLv2 checkpoint path")
    parser.add_argument("--offline", action="store_true", help="Disable Hugging Face auto-download")
    parser.add_argument("--score-chunk-size", type=int, default=2000, help="OOT scoring chunk size (0 disables)")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Stratified cap on training context rows")
    parser.add_argument("--save-model", type=Path, default=None, help="Save fitted TabICLClassifier pickle")
    parser.add_argument("--load-model", type=Path, default=None, help="Load fitted TabICLClassifier pickle")
    parser.add_argument(
        "--save-model-weights",
        action="store_true",
        help="Embed pretrained weights inside --save-model for fully self-contained offline reload",
    )
    parser.add_argument("--skip-baseline", action="store_true", help="Skip LightGBM and HistGBDT baseline fit/predict")
    parser.add_argument("--output-format", type=str, choices=["csv", "parquet"], default="csv")
    parser.add_argument("--full-scored", action="store_true", help="Write all scored OOT rows instead of head(200)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    out = run_oot_experiment(
        n_train=args.n_train,
        n_oot=args.n_oot,
        seed=args.seed,
        device=args.device,
        n_estimators=args.n_estimators,
        output_dir=args.output_dir,
        input_path=args.input_path,
        batch_size=args.batch_size,
        kv_cache=args.kv_cache,
        n_jobs=args.n_jobs,
        model_path=args.model_path,
        allow_auto_download=not args.offline,
        score_chunk_size=args.score_chunk_size,
        max_train_rows=args.max_train_rows,
        save_model_path=args.save_model,
        load_model_path=args.load_model,
        save_model_weights=args.save_model_weights,
        skip_baseline=args.skip_baseline,
        scored_format=args.output_format,
        full_scored=args.full_scored,
    )
    if out["report_md"]:
        print(out["report_md"])
    rt = out["runtime"]
    print(
        f"Runtime: device={rt['device']}, threads={rt['threads']}, "
        f"n_estimators={rt['n_estimators']}, batch_size={rt['batch_size']}, "
        f"kv_cache={rt['kv_cache']}, chunk_size={rt['score_chunk_size']}, "
        f"train_used={rt['train_used']}, oot_scored={rt['oot_scored']}"
    )
    t = out["timings"]
    print(
        f"Timings: tabicl_fit={t['tabicl_fit_s']:.2f}s, "
        f"tabicl_predict={t['tabicl_predict_s']:.2f}s, "
        f"lgbm_fit={t['lgbm_fit_s']:.2f}s, "
        f"lgbm_predict={t['lgbm_predict_s']:.2f}s, "
        f"hgb_total={t['hgb_total_s']:.2f}s"
    )
    print("Saved artifacts:")
    for key, path in out["artifacts"].items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
