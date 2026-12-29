"""CLI entrypoint for standalone TabICLv2-only model training and serialization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from card_fee_tabicl.common import read_tabular
from card_fee_tabicl.tabicl_model import TabICLTrainConfig, train_tabicl


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save a TabICLv2-only classifier (no LightGBM or HistGBDT imports)."
    )
    parser.add_argument("--train-data", type=Path, required=True, help="Parquet/CSV file or part-file directory")
    parser.add_argument("--target-col", type=str, required=True, help="Name of target label column")
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("artifacts/tabicl_only/model.pkl"),
        help="Destination path for saved TabICLClassifier bundle",
    )
    parser.add_argument("--val-data", type=Path, default=None, help="Optional separate validation dataset")
    parser.add_argument("--val-size", type=float, default=0.0, help="Optional holdout fraction from train-data")
    parser.add_argument("--split-col", type=str, default=None, help="Optional column defining train/val splits")
    parser.add_argument("--train-split", type=str, default="train", help="Value of --split-col used for training")
    parser.add_argument("--val-split", type=str, default=None, help="Value of --split-col used for validation")
    parser.add_argument("--feature-cols", type=str, default=None, help="Comma-separated feature columns")
    parser.add_argument("--categorical-cols", type=str, default=None, help="Comma-separated categorical columns")
    parser.add_argument("--drop-cols", type=str, default=None, help="Comma-separated columns to exclude")
    parser.add_argument("--positive-class", type=str, default=None, help="Positive class label (binary only)")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Stratified cap on context rows")
    parser.add_argument("--device", type=str, default=None, help="e.g. cpu, mps, cuda (default: auto)")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--kv-cache", type=str, choices=["auto", "kv", "repr", "none"], default="auto")
    parser.add_argument("--score-chunk-size", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU threads (default: detect CML/cgroup quota)")
    parser.add_argument("--model-path", type=Path, default=None, help="Local TabICLv2 checkpoint path")
    parser.add_argument("--offline", action="store_true", help="Disable Hugging Face auto-download")
    parser.add_argument(
        "--save-model-weights",
        action="store_true",
        help="Embed pretrained weights in saved pickle for self-contained offline reload",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path for validation metrics")
    args = parser.parse_args()

    if args.val_split is not None and args.split_col is None:
        raise SystemExit("--val-split requires --split-col.")

    raw_df = read_tabular(args.train_data)
    drop_cols = _parse_csv_list(args.drop_cols) or []
    val_df = None

    if args.split_col is not None:
        if args.split_col not in raw_df.columns:
            raise SystemExit(f"split column {args.split_col!r} not found in {args.train_data}.")
        split_values = raw_df[args.split_col].astype(str)
        train_df = raw_df.loc[split_values == args.train_split].reset_index(drop=True)
        if args.split_col not in drop_cols:
            drop_cols.append(args.split_col)
        if args.val_data is None and args.val_split is not None:
            val_df = raw_df.loc[split_values == args.val_split].reset_index(drop=True)
    else:
        train_df = raw_df

    if args.val_data is not None:
        val_df = read_tabular(args.val_data)

    config = TabICLTrainConfig(
        device=args.device,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        kv_cache=args.kv_cache,
        n_jobs=args.n_jobs,
        model_path=args.model_path,
        allow_auto_download=not args.offline,
        max_train_rows=args.max_train_rows,
        score_chunk_size=args.score_chunk_size,
        save_model_weights=args.save_model_weights,
        seed=args.seed,
    )

    out = train_tabicl(
        train_df,
        target_col=args.target_col,
        model_out=args.model_out,
        val_df=val_df,
        val_size=args.val_size,
        feature_cols=_parse_csv_list(args.feature_cols),
        categorical_cols=_parse_csv_list(args.categorical_cols),
        drop_cols=drop_cols or None,
        positive_class=args.positive_class,
        config=config,
    )

    rt = out["runtime"]
    tm = out["timings"]
    print(f"Saved model:    {out['model_path']}")
    print(f"Saved metadata: {out['metadata_path']}")
    print(
        f"Runtime: device={rt['device']}, threads={rt['threads']}, "
        f"n_estimators={rt['n_estimators']}, batch_size={rt['batch_size']}, "
        f"kv_cache={rt['kv_cache']}, train_used={rt['train_rows_used']}/{rt['train_rows_available']}, "
        f"val_rows={rt['val_rows']}, features={rt['n_features']}, classes={rt['n_classes']}"
    )
    print(
        f"Timings: fit={tm['fit_s']:.2f}s, save={tm['save_s']:.2f}s, "
        f"val_predict={tm['val_predict_s']:.2f}s"
    )
    if out["val_metrics"] is not None:
        print(f"Validation metrics: {json.dumps(out['val_metrics'])}")
        if args.metrics_out is not None:
            args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_out.write_text(json.dumps(out["val_metrics"], indent=2) + "\n", encoding="utf-8")
            print(f"Saved metrics:  {args.metrics_out}")


if __name__ == "__main__":
    main()
