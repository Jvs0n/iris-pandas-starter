"""Command-line entry point for the Iris pandas starter pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .benchmark import run_vectorization_benchmark
from .io import load_iris_csv, load_species_metadata, save_parquet
from .plots import (
    plot_pandas_architecture,
    plot_petal_scatter_and_area,
    plot_vectorization_benchmark,
)
from .transform import (
    aggregate_by_species,
    audit_quality,
    build_size_tier_crosstab,
    run_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Iris pandas data processing pipeline."
    )
    parser.add_argument(
        "--iris-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "iris.csv",
        help="Path to input Iris CSV file.",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "species_metadata.csv",
        help="Path to botanical species metadata CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory for processed Parquet/CSV/JSON outputs.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Directory for PNG figures (defaults to <output-dir>/figures).",
    )
    parser.add_argument(
        "--run-benchmark",
        action="store_true",
        help="Run the 150,000-row vectorization micro-benchmark.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_iris_csv(args.iris_csv)
    metadata_df = load_species_metadata(args.metadata_csv)

    raw_audit = audit_quality(raw_df)
    processed_df = run_pipeline(raw_df, metadata=metadata_df)
    species_summary = aggregate_by_species(processed_df)
    crosstab = build_size_tier_crosstab(processed_df)
    corr_matrix = processed_df[
        [
            "sepal_length_cm",
            "sepal_width_cm",
            "petal_length_cm",
            "petal_width_cm",
            "petal_area_cm2",
        ]
    ].corr().round(3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = save_parquet(processed_df, args.output_dir / "iris_enriched.parquet")
    species_summary.to_csv(args.output_dir / "species_summary.csv", index=False)

    report: dict[str, object] = {
        "pandas_version": pd.__version__,
        "raw_audit": raw_audit,
        "processed_rows": int(len(processed_df)),
        "parquet_bytes": parquet_path.stat().st_size,
        "csv_bytes": args.iris_csv.stat().st_size,
        "species_summary": species_summary.to_dict(orient="records"),
        "size_tier_crosstab": crosstab.to_dict(orient="index"),
        "correlation_matrix": corr_matrix.to_dict(),
    }

    figures_dir = (
        args.figures_dir
        if args.figures_dir is not None
        else args.output_dir / "figures"
    )
    plot_pandas_architecture(figures_dir / "pandas-architecture.png")
    plot_petal_scatter_and_area(
        processed_df, figures_dir / "iris-petal-analysis.png"
    )

    if args.run_benchmark:
        bench_df = run_vectorization_benchmark(processed_df, repeat_factor=1000, runs=3)
        bench_df.to_csv(args.output_dir / "vectorization_benchmark.csv", index=False)
        report["vectorization_benchmark"] = bench_df.to_dict(orient="records")
        plot_vectorization_benchmark(
            bench_df, figures_dir / "pandas-vectorization-benchmark.png"
        )

    (args.output_dir / "pipeline_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
