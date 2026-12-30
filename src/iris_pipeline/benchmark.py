"""Reproducible micro-benchmark: row-by-row loops vs. vectorized pandas."""

from __future__ import annotations

import time

import pandas as pd


def compute_petal_area_iterrows(df: pd.DataFrame) -> pd.Series:
    """Anti-pattern: row-wise iteration with DataFrame.iterrows()."""
    values = [
        row["petal_length_cm"] * row["petal_width_cm"]
        for _, row in df.iterrows()
    ]
    return pd.Series(values, index=df.index, name="petal_area_cm2")


def compute_petal_area_apply(df: pd.DataFrame) -> pd.Series:
    """Row-wise Python callback via DataFrame.apply(axis=1)."""
    return df.apply(
        lambda row: row["petal_length_cm"] * row["petal_width_cm"],
        axis=1,
    )


def compute_petal_area_vectorized(df: pd.DataFrame) -> pd.Series:
    """Idiomatic vectorized arithmetic delegated to compiled C/NumPy loops."""
    return df["petal_length_cm"] * df["petal_width_cm"]


def run_vectorization_benchmark(
    iris_df: pd.DataFrame, repeat_factor: int = 1000, runs: int = 3
) -> pd.DataFrame:
    """Scale Iris (150 * repeat_factor rows) and time three execution styles."""
    scaled = pd.concat([iris_df] * repeat_factor, ignore_index=True)
    methods = [
        ("iterrows() loop", compute_petal_area_iterrows),
        ("apply(axis=1)", compute_petal_area_apply),
        ("Vectorized arithmetic", compute_petal_area_vectorized),
    ]

    records: list[dict[str, object]] = []
    for label, fn in methods:
        durations_ms: list[float] = []
        for _ in range(runs):
            start = time.perf_counter()
            _ = fn(scaled)
            durations_ms.append((time.perf_counter() - start) * 1000.0)
        best_ms = min(durations_ms)
        records.append(
            {
                "method": label,
                "rows": len(scaled),
                "best_ms": round(best_ms, 3),
                "median_ms": round(sorted(durations_ms)[len(durations_ms) // 2], 3),
            }
        )

    result = pd.DataFrame(records)
    vectorized_ms = float(
        result.loc[result["method"] == "Vectorized arithmetic", "best_ms"].iloc[0]
    )
    result["slowdown_vs_vectorized"] = (result["best_ms"] / vectorized_ms).round(1)
    return result
