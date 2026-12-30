"""Iris data processing pipeline demonstrating idiomatic pandas."""

from .io import load_iris_csv, load_species_metadata, save_parquet
from .transform import (
    aggregate_by_species,
    clean_iris,
    engineer_features,
    enrich_with_metadata,
    run_pipeline,
)

__all__ = [
    "aggregate_by_species",
    "clean_iris",
    "engineer_features",
    "enrich_with_metadata",
    "load_iris_csv",
    "load_species_metadata",
    "run_pipeline",
    "save_parquet",
]
