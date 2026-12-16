"""Read columns from the tables the evaluation code is given, without importing polars.

A "table" is a polars DataFrame (what src.data.api returns), a dict of columns
{"article_idx": [...], ...}, or a list of row dicts [{"article_idx": 1}, ...].
"""
from __future__ import annotations

from collections.abc import Mapping


def has_column(table, name: str) -> bool:
    if isinstance(table, Mapping):
        return name in table
    if hasattr(table, "columns"):
        return name in table.columns
    return bool(table) and name in table[0]


def column(table, name: str) -> list:
    """One column as a list of Python values."""
    if isinstance(table, Mapping) or hasattr(table, "columns"):
        values = table[name]
        return values.to_list() if hasattr(values, "to_list") else list(values)
    return [row[name] for row in table]
