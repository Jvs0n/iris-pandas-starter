# Iris pandas Starter Project

Companion Python sample repository for the technical starter's guide *Introduction to pandas* (`SY2627.5EHIF.Chen.Pandas.pdf`).

## What This Project Demonstrates

1. **Ingestion & Schema Validation** (`pd.read_csv`, explicit dtypes, missing-value auditing).
2. **Data Cleaning** (deduplication, string normalization, range filtering, group-wise median imputation via `groupby().transform()`).
3. **Vectorized Feature Engineering** (method chaining with `.assign()` and `.pipe()`, discretization with `pd.cut()`).
4. **Split-Apply-Combine Aggregation** (`groupby().agg()`, pivot tables, correlation matrix).
5. **Relational Enrichment** (`pd.merge(..., how="left", validate="many_to_one")`).
6. **Columnar Persistence** (Apache Parquet round-trip via PyArrow).
7. **Reproducible Visualization & Vectorization Benchmark** (`matplotlib` figures used in the technical paper).

## Quick Start

```bash
uv sync
uv run pytest -v
uv run iris-pipeline --output-dir outputs --run-benchmark
```
