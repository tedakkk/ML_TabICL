"""CLI entrypoint for standalone TabICLv2-only batch prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from card_fee_tabicl.common import read_tabular
from card_fee_tabicl.tabicl_model import predict_tabicl


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run batch prediction using a saved TabICLv2-only model bundle."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to saved TabICLClassifier bundle")
    parser.add_argument("--input-data", type=Path, required=True, help="Parquet/CSV file or part-file directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/tabicl_only/predictions.csv"),
        help="Destination CSV or Parquet path for predictions",
    )
    parser.add_argument("--split-col", type=str, default=None, help="Optional split column to filter rows")
    parser.add_argument("--split-value", type=str, default=None, help="Value of --split-col to score")
    parser.add_argument("--id-cols", type=str, default=None, help="Comma-separated columns to keep in output")
    parser.add_argument("--include-features", action="store_true", help="Include input feature columns in output")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for binary classification")
    parser.add_argument("--device", type=str, default=None, help="e.g. cpu, mps, cuda (default: saved/auto)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--score-chunk-size", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU threads (default: detect CML/cgroup quota)")
    parser.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path for evaluation metrics")
    args = parser.parse_args()

    if (args.split_col is None) ^ (args.split_value is None):
        raise SystemExit("--split-col and --split-value must be provided together.")

    input_df = read_tabular(args.input_data)
    if args.split_col is not None:
        if args.split_col not in input_df.columns:
            raise SystemExit(f"split column {args.split_col!r} not found in {args.input_data}.")
        input_df = input_df.loc[input_df[args.split_col].astype(str) == args.split_value].reset_index(drop=True)

    out = predict_tabicl(
        input_df,
        model_path=args.model,
        output_path=args.output,
        id_cols=_parse_csv_list(args.id_cols),
        include_features=args.include_features,
        threshold=args.threshold,
        device=args.device,
        batch_size=args.batch_size,
        score_chunk_size=args.score_chunk_size,
        n_jobs=args.n_jobs,
    )

    rt = out["runtime"]
    tm = out["timings"]
    print(f"Saved predictions: {out['output_path']} ({rt['rows_scored']} rows)")
    print(
        f"Runtime: device={rt['device']}, threads={rt['threads']}, "
        f"batch_size={rt['batch_size']}, chunk_size={rt['score_chunk_size']}, "
        f"features={rt['n_features']}, classes={rt['n_classes']}"
    )
    print(f"Timings: load={tm['load_s']:.2f}s, predict={tm['predict_s']:.2f}s")
    if out["metrics"] is not None:
        print(f"Evaluation metrics: {json.dumps(out['metrics'])}")
        if args.metrics_out is not None:
            args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_out.write_text(json.dumps(out["metrics"], indent=2) + "\n", encoding="utf-8")
            print(f"Saved metrics:     {args.metrics_out}")


if __name__ == "__main__":
    main()
