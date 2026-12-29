"""Lưu trữ: Parquet (cột, nén, có schema) + DuckDB (truy vấn SQL, backend cho tool SQL của agent ở GĐ6)."""

from __future__ import annotations

import json

import duckdb
import pandas as pd

from tripbot.config import settings

TABLES = ("documents", "places", "mentions")


def _jsonify(df: pd.DataFrame) -> pd.DataFrame:
    """Cột lồng nhau (dict) -> chuỗi JSON để Parquet/DuckDB đọc phẳng; list giữ nguyên."""
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, dict)).any():
            df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
    return df


def write_parquet(name: str, rows: list[dict]) -> None:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    df = _jsonify(pd.DataFrame(rows))
    if name == "places":
        # sources/ opening_hours là cấu trúc lồng: giữ dạng JSON string cho dễ truy vấn
        df["sources"] = df["sources"].map(lambda v: json.dumps(list(v), ensure_ascii=False, default=str))
    for c in df.columns:
        if c.endswith("_at"):
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    df.to_parquet(settings.processed_dir / f"{name}.parquet", index=False)


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(settings.processed_dir / "tripbot.duckdb"), read_only=read_only)


def write_duckdb() -> None:
    path = settings.processed_dir / "tripbot.duckdb"
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    for t in TABLES:
        con.execute(
            f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{(settings.processed_dir / (t + '.parquet')).as_posix()}')"
        )
    con.close()
