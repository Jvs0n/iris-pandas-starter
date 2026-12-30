"""Core pandas transformations: cleaning, feature engineering, aggregation, and joins."""

from __future__ import annotations

import pandas as pd

from .io import NUMERIC_COLUMNS


def audit_quality(df: pd.DataFrame) -> dict[str, object]:
    """Return a concise data-quality summary for inspection and logging."""
    return {
        "row_count": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "non_positive_values": {
            col: int((df[col] <= 0).sum())
            for col in NUMERIC_COLUMNS
            if col in df.columns
        },
    }


def clean_iris(df: pd.DataFrame, deduplicate: bool = True) -> pd.DataFrame:
    """Clean raw Iris observations using idiomatic, side-effect-free pandas operations.

    Steps:
    1. Normalize species labels (strip whitespace, lowercase).
    2. Drop rows missing the species label, and optionally drop exact duplicates.
    3. Replace non-positive physical measurements with NA.
    4. Impute missing numeric values using the species-level median via
       groupby().transform("median"), falling back to global median if needed.
    """
    cleaned = df.copy()
    cleaned["species"] = cleaned["species"].astype("string").str.strip().str.lower()
    cleaned = cleaned.dropna(subset=["species"])
    if deduplicate:
        cleaned = cleaned.drop_duplicates()

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned[col] = cleaned[col].mask(cleaned[col] <= 0)
        group_medians = cleaned.groupby("species")[col].transform("median")
        cleaned[col] = cleaned[col].fillna(group_medians).fillna(cleaned[col].median())

    return cleaned.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add vectorized morphological features and categorical petal-size tiers."""
    sepal_area = (df["sepal_length_cm"] * df["sepal_width_cm"]).round(3)
    petal_area = (df["petal_length_cm"] * df["petal_width_cm"]).round(3)
    aspect_ratio = (df["petal_length_cm"] / df["petal_width_cm"]).round(3)
    size_tier = pd.cut(
        petal_area,
        bins=[0.0, 2.0, 8.0, float("inf")],
        labels=["small", "medium", "large"],
        right=True,
    )
    return df.assign(
        sepal_area_cm2=sepal_area,
        petal_area_cm2=petal_area,
        petal_aspect_ratio=aspect_ratio,
        petal_size_tier=size_tier,
    )


def enrich_with_metadata(
    df: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    """Left-join botanical species metadata with strict many-to-one key validation."""
    meta_norm = metadata.assign(
        species=metadata["species"].astype("string").str.strip().str.lower()
    )
    return pd.merge(
        df,
        meta_norm,
        on="species",
        how="left",
        validate="many_to_one",
    )


def aggregate_by_species(df: pd.DataFrame) -> pd.DataFrame:
    """Compute species-level summary statistics using named aggregations."""
    summary = (
        df.groupby("species", observed=True)
        .agg(
            sample_count=("sepal_length_cm", "count"),
            sepal_length_mean=("sepal_length_cm", "mean"),
            sepal_length_std=("sepal_length_cm", "std"),
            sepal_width_mean=("sepal_width_cm", "mean"),
            petal_length_mean=("petal_length_cm", "mean"),
            petal_length_std=("petal_length_cm", "std"),
            petal_width_mean=("petal_width_cm", "mean"),
            petal_area_mean=("petal_area_cm2", "mean"),
            petal_area_median=("petal_area_cm2", "median"),
        )
        .round(3)
        .reset_index()
    )
    return summary


def build_size_tier_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot count of observations by species and engineered petal_size_tier."""
    return pd.pivot_table(
        df,
        index="species",
        columns="petal_size_tier",
        values="petal_area_cm2",
        aggfunc="count",
        fill_value=0,
        observed=False,
    )


def run_pipeline(
    raw_df: pd.DataFrame, metadata: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Execute the complete cleaning, feature engineering, and enrichment pipeline."""
    result = raw_df.pipe(clean_iris).pipe(engineer_features)
    if metadata is not None:
        result = result.pipe(enrich_with_metadata, metadata=metadata)
    return result
