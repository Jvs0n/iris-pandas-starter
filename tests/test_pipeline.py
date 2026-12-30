"""Unit and integration tests for the Iris pandas pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from iris_pipeline.benchmark import (
    compute_petal_area_apply,
    compute_petal_area_iterrows,
    compute_petal_area_vectorized,
)
from iris_pipeline.io import load_iris_csv, load_species_metadata, save_parquet
from iris_pipeline.transform import (
    aggregate_by_species,
    audit_quality,
    build_size_tier_crosstab,
    clean_iris,
    engineer_features,
    enrich_with_metadata,
    run_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IRIS_CSV = PROJECT_ROOT / "data" / "iris.csv"
META_CSV = PROJECT_ROOT / "data" / "species_metadata.csv"


def test_load_iris_csv_validates_schema(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("sepal_length_cm,species\n5.1,setosa\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_iris_csv(bad_csv)


def test_clean_iris_handles_dirty_records_without_mutating_input() -> None:
    dirty = pd.DataFrame(
        {
            "sepal_length_cm": [5.1, 5.1, 4.9, -2.0, 6.2, np.nan],
            "sepal_width_cm": [3.5, 3.5, 3.0, 3.2, 2.9, 3.1],
            "petal_length_cm": [1.4, 1.4, 1.4, 1.3, 4.3, 4.5],
            "petal_width_cm": [0.2, 0.2, 0.2, 0.2, 1.3, 1.5],
            "species": [" Setosa ", " Setosa ", "setosa", "SETOSA", "versicolor", "versicolor"],
        }
    )
    original_snapshot = dirty.copy(deep=True)

    cleaned = clean_iris(dirty)

    # Copy-on-Write / pure function guarantee: caller DataFrame unchanged
    pd.testing.assert_frame_equal(dirty, original_snapshot)
    # Exact duplicate dropped -> 5 rows remain
    assert len(cleaned) == 5
    # Normalized labels
    assert set(cleaned["species"]) == {"setosa", "versicolor"}
    # Non-positive value (-2.0) and NaN imputed by species median
    assert cleaned["sepal_length_cm"].isna().sum() == 0
    assert (cleaned["sepal_length_cm"] > 0).all()
    assert cleaned.loc[2, "sepal_length_cm"] == pytest.approx(5.0)  # median of [5.1, 4.9]
    assert cleaned.loc[4, "sepal_length_cm"] == pytest.approx(6.2)  # median of [6.2]


def test_canonical_uci_iris_statistics_and_pipeline() -> None:
    raw = load_iris_csv(IRIS_CSV)
    metadata = load_species_metadata(META_CSV)

    # Note: Canonical UCI Iris contains 150 rows including 1 exact duplicate observation
    # (rows 101 and 142 in 0-based UCI indexing are identical virginica measurements).
    assert len(raw) == 150
    audit = audit_quality(raw)
    assert audit["row_count"] == 150

    enriched = run_pipeline(raw, metadata=metadata)
    assert enriched["botanical_name"].isna().sum() == 0
    assert {"sepal_area_cm2", "petal_area_cm2", "petal_aspect_ratio", "petal_size_tier"} <= set(
        enriched.columns
    )

    summary = aggregate_by_species(enriched).set_index("species")
    # Setosa always has all 50 unique observations with mean sepal_length 5.006 cm
    assert summary.loc["setosa", "sample_count"] == 50
    assert summary.loc["setosa", "sepal_length_mean"] == pytest.approx(5.006, abs=0.001)
    assert summary.loc["setosa", "petal_length_mean"] == pytest.approx(1.462, abs=0.001)

    crosstab = build_size_tier_crosstab(enriched)
    assert crosstab.loc["setosa", "small"] == 50
    assert crosstab.loc["setosa", "large"] == 0


def test_enrich_rejects_duplicate_metadata_keys() -> None:
    iris = load_iris_csv(IRIS_CSV).head(5)
    dup_meta = pd.DataFrame(
        {
            "species": ["setosa", "setosa"],
            "botanical_name": ["Iris setosa", "Iris setosa dup"],
            "native_region": ["A", "B"],
            "bloom_season": ["Spring", "Summer"],
        }
    )
    with pytest.raises(pd.errors.MergeError):
        enrich_with_metadata(iris, dup_meta)


def test_vectorized_and_loop_implementations_match() -> None:
    sample = engineer_features(load_iris_csv(IRIS_CSV).head(20))
    vec = compute_petal_area_vectorized(sample)
    app = compute_petal_area_apply(sample)
    itr = compute_petal_area_iterrows(sample)

    pd.testing.assert_series_equal(vec, app, check_names=False)
    pd.testing.assert_series_equal(vec, itr, check_names=False)


def test_parquet_round_trip(tmp_path: Path) -> None:
    raw = load_iris_csv(IRIS_CSV)
    metadata = load_species_metadata(META_CSV)
    enriched = run_pipeline(raw, metadata=metadata)

    out_path = save_parquet(enriched, tmp_path / "iris.parquet")
    reloaded = pd.read_parquet(out_path)

    assert len(reloaded) == len(enriched)
    assert list(reloaded.columns) == list(enriched.columns)
    assert reloaded["petal_area_cm2"].sum() == pytest.approx(
        enriched["petal_area_cm2"].sum()
    )


def test_cli_generates_figures_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iris_pipeline.main import main

    monkeypatch.setattr(
        "sys.argv",
        ["iris-pipeline", "--output-dir", str(tmp_path)],
    )
    main()

    assert (tmp_path / "iris_enriched.parquet").is_file()
    assert (tmp_path / "pipeline_report.json").is_file()
    assert (tmp_path / "figures" / "pandas-architecture.png").is_file()
    assert (tmp_path / "figures" / "iris-petal-analysis.png").is_file()
