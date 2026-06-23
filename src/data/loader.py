from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DATASET_CANDIDATES = [
    Path("product_repetition_plus20(1).csv"),
    Path("/mnt/data/product_repetition_plus20(1).csv"),
]

DEFAULT_COLUMNS = [
    "product_name",
    "product_class",
    "category hierarchy",
    "product_description",
]


@dataclass(frozen=True)
class PreparedCorpus:
    dataframe: pd.DataFrame
    corpus: list[str]
    product_names: list[str]
    word_counts: list[int]
    char_counts: list[int]


def find_default_dataset() -> str:
    for candidate in DEFAULT_DATASET_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return str(DEFAULT_DATASET_CANDIDATES[0])


def count_csv_data_rows(path: str) -> int:
    """Count data rows without loading the whole dataset into memory."""
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        line_count = sum(1 for _ in handle)
    return max(0, line_count - 1)


def read_product_csv(path: str, max_rows: int | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="\t", encoding="utf-8-sig", nrows=max_rows)
    except Exception:
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", nrows=max_rows)


def clean_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def prepare_corpus(
    dataframe: pd.DataFrame,
    selected_columns: Iterable[str],
    tokenizer,
) -> PreparedCorpus:
    columns = list(selected_columns)
    prepared = dataframe.copy()
    for column in columns:
        prepared[column] = prepared[column].fillna("").astype(str)

    corpus = (
        prepared[columns]
        .agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .tolist()
    )
    product_names = (
        prepared["product_name"].fillna("").astype(str).tolist()
        if "product_name" in prepared.columns
        else [f"Document {index}" for index in range(len(prepared))]
    )
    word_counts = [len(tokenizer(document)) for document in corpus]
    char_counts = [len(document) for document in corpus]
    return PreparedCorpus(prepared, corpus, product_names, word_counts, char_counts)
