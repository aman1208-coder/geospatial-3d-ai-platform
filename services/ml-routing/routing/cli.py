"""Reproducible CLI for Phase 4 synthetic data, validation, training, CI gates, and promotion."""

import argparse
import json
import sys
from pathlib import Path

from routing.config import settings
from routing.data.preprocessing import prepare_chronological_splits
from routing.data.schema import describe_data_dictionary, load_telemetry_file
from routing.data.synthetic import generate_synthetic_telemetry
from routing.models.lstm_forecaster import LSTMHyperparameters
from routing.models.pipeline import run_reproducible_training_pipeline
from routing.models.xgboost_forecaster import XGBoostHyperparameters
from routing.registry.manager import ModelRegistryManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 4 Predictive Routing ML CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data-dictionary", help="Print JSON data contract and PII exclusions.")

    p_syn = sub.add_parser("generate-synthetic", help="Generate labeled synthetic telemetry CSV.")
    p_syn.add_argument("--output", required=True, help="Output .csv or .parquet path.")
    p_syn.add_argument("--days", type=int, default=8)
    p_syn.add_argument("--seed", type=int, default=42)

    p_val = sub.add_parser("validate-data", help="Validate CSV/Parquet telemetry and PII rules.")
    p_val.add_argument("--input", required=True, help="Input .csv or .parquet path.")

    p_trn = sub.add_parser(
        "train-evaluate",
        help="Run embargoed time-split training, baseline evaluation, and CI promotion gates.",
    )
    p_trn.add_argument("--dataset", default="", help="Optional CSV/Parquet path (else synthetic).")
    p_trn.add_argument("--synthetic-days", type=int, default=8)
    p_trn.add_argument("--registry-dir", default=str(settings.model_registry_dir))
    p_trn.add_argument("--version-tag", default="")
    p_trn.add_argument("--no-auto-promote", action="store_true")
    p_trn.add_argument("--report-out", default="", help="Optional JSON summary output path.")

    p_prm = sub.add_parser("promote", help="Promote a verified staging bundle to champion.")
    p_prm.add_argument("--version", required=True)
    p_prm.add_argument("--registry-dir", default=str(settings.model_registry_dir))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "data-dictionary":
        print(json.dumps(describe_data_dictionary(), indent=2))
        return 0

    if args.command == "generate-synthetic":
        ds = generate_synthetic_telemetry(
            days=args.days,
            bucket_minutes=settings.bucket_minutes,
            seed=args.seed,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() in (".parquet", ".pq"):
            ds.dataframe.to_parquet(out_path, index=False)
        else:
            ds.dataframe.to_csv(out_path, index=False)
        print(
            json.dumps(
                {
                    "output": str(out_path),
                    "dataset_version": ds.dataset_version,
                    "is_synthetic": ds.is_synthetic,
                    "rows": ds.num_rows,
                    "segments": ds.num_segments,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "validate-data":
        ds = load_telemetry_file(
            args.input,
            is_synthetic=False,
            bucket_minutes=settings.bucket_minutes,
        )
        print(
            json.dumps(
                {
                    "valid": True,
                    "dataset_version": ds.dataset_version,
                    "rows": ds.num_rows,
                    "segments": ds.num_segments,
                    "min_timestamp_utc": ds.min_timestamp_utc,
                    "max_timestamp_utc": ds.max_timestamp_utc,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train-evaluate":
        if args.dataset:
            ds = load_telemetry_file(
                args.dataset,
                is_synthetic=False,
                bucket_minutes=settings.bucket_minutes,
            )
        else:
            if not settings.allow_synthetic_sample_pipeline:
                print("Synthetic sample pipeline disabled in current environment.", file=sys.stderr)
                return 2
            ds = generate_synthetic_telemetry(
                days=args.synthetic_days,
                bucket_minutes=settings.bucket_minutes,
                seed=settings.random_seed,
            )

        splits = prepare_chronological_splits(
            ds,
            bucket_minutes=settings.bucket_minutes,
            horizon_minutes=settings.horizon_minutes,
            lookback_steps=settings.lookback_steps,
        )
        result = run_reproducible_training_pipeline(
            splits,
            lstm_params=LSTMHyperparameters(
                seed=settings.random_seed,
                cpu_threads=settings.ml_cpu_threads,
            ),
            xgb_params=XGBoostHyperparameters(
                seed=settings.random_seed,
                cpu_threads=settings.ml_cpu_threads,
            ),
            device=settings.compute_device,
        )
        registry = ModelRegistryManager(
            Path(args.registry_dir),
            mlflow_enabled=settings.mlflow_enabled,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=settings.mlflow_experiment_name,
            device=settings.compute_device,
        )
        manifest, gate_report = registry.register_and_gate(
            result,
            auto_promote_on_pass=not args.no_auto_promote,
            min_relative_rmse_improvement=settings.gate_min_relative_rmse_improvement,
            max_single_predict_ms=settings.gate_max_single_predict_ms,
            version_tag=args.version_tag or None,
        )
        payload = {
            "bundle_version": manifest["bundle_version"],
            "status": manifest["status"],
            "promotion_gate": gate_report.to_dict(),
            "evaluation": result.evaluation_summary_dict(),
        }
        if args.report_out:
            out_file = Path(args.report_out)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0 if gate_report.passed else 1

    if args.command == "promote":
        registry = ModelRegistryManager(Path(args.registry_dir), device=settings.compute_device)
        manifest = registry.promote_staging_version(args.version)
        print(
            json.dumps(
                {"promoted_version": manifest["bundle_version"], "status": manifest["status"]},
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
