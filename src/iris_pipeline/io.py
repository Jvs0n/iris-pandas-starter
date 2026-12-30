"""I/O helpers for loading and persisting Iris tabular data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS: tuple[str, ...] = (
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
    "species",
)

NUMERIC_COLUMNS: tuple[str, ...] = EXPECTED_COLUMNS[:4]


def load_iris_csv(path: Path | str) -> pd.DataFrame:
    """Load an Iris CSV file and validate that required columns exist."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def load_species_metadata(path: Path | str) -> pd.DataFrame:
    """Load botanical reference metadata keyed by normalized species name."""
    df = pd.read_csv(path)
    required = {"species", "botanical_name", "native_region", "bloom_season"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    return df


def save_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    """Persist a DataFrame to Apache Parquet using PyArrow."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, engine="pyarrow", index=False)
    return output
