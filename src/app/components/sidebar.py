from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src.core.config import BM25Config, NGramConfig, PreprocessingConfig, SearchConfig
from src.data.loader import DEFAULT_COLUMNS, count_csv_data_rows, find_default_dataset


SEARCH_ALGORITHMS = [
    "BM25",
    "TF-IDF",
    "Jaccard",
    "NGram",
    "Levenshtein",
    "NGram + Levenshtein",
]

DEFAULT_TABLE_COLUMNS = [
    "algorithm",
    "rank",
    "doc_id",
    "document",
    "score",
    "percentage",
    "query_tf",
    "query_used",
]

ALL_TABLE_COLUMNS = [
    "algorithm",
    "rank",
    "doc_id",
    "document",
    "score",
    "percentage",
    "query_tf",
    "execution_time_ms",
    "returned_documents",
    "top_document",
    "query_used",
    "common_terms",
    "query_term_count",
    "document_term_count",
    "union_terms",
]

GRAPH_OPTIONS = [
    "Scores par frequence de requete",
    "Pourcentages par frequence de requete",
    "Meilleur resultat par algorithme",
    "Comparaison des suggestions",
]


@dataclass(frozen=True)
class DatasetControls:
    dataset_path: str
    max_rows: int


@dataclass(frozen=True)
class SidebarState:
    selected_columns: list[str]
    config: SearchConfig
    display_columns: list[str]
    graph_options: list[str]
    show_result_cards: bool
    use_correction: bool


def render_dataset_controls() -> DatasetControls:
    with st.sidebar:
        st.header("Configuration")
        dataset_path = st.text_input("Chemin du dataset CSV", value=find_default_dataset())
        try:
            row_count = count_csv_data_rows(dataset_path)
        except OSError:
            row_count = 50000
        upper_bound = max(1, row_count)
        max_rows = st.slider(
            "Nombre de lignes a charger",
            min_value=1,
            max_value=upper_bound,
            value=min(8000, upper_bound),
            step=min(100, upper_bound),
        )
        st.caption(f"Limite superieure: {upper_bound:,} lignes")
    return DatasetControls(dataset_path, max_rows)


def render_search_controls(raw_df: pd.DataFrame) -> SidebarState:
    with st.sidebar:
        st.divider()
        st.subheader("Corpus")
        text_columns = [column for column in raw_df.columns if raw_df[column].dtype == "object"]
        default_columns = [column for column in DEFAULT_COLUMNS if column in raw_df.columns] or text_columns[:3]
        selected_columns = st.multiselect(
            "Colonnes utilisees pour construire le corpus",
            options=list(raw_df.columns),
            default=default_columns,
        )

        st.divider()
        st.subheader("Algorithmes")
        selected_algorithms = st.multiselect(
            "Algorithmes a comparer",
            options=SEARCH_ALGORITHMS,
            default=["BM25", "TF-IDF", "Jaccard"],
        )
        boolean_operator = st.radio(
            "Filtre booleen avant classement",
            options=["NONE", "AND", "OR"],
            horizontal=True,
            index=0,
        )
        top_k = st.slider("Top K", min_value=1, max_value=max(1, min(len(raw_df), 500)), value=5)

        st.divider()
        st.subheader("BM25")
        k1 = st.slider("k1", min_value=0.1, max_value=3.0, value=1.5, step=0.1)
        b = st.slider("b", min_value=0.0, max_value=1.0, value=0.75, step=0.05)

        st.divider()
        st.subheader("N-Gram")
        ngram_mode_label = st.selectbox("Mode N-Gram", ["word", "char"], index=0)
        ngram_size = st.slider("Taille n", min_value=1, max_value=5, value=3)
        include_unigrams = st.checkbox("Inclure les unigrams", value=True)

        st.divider()
        st.subheader("Levenshtein")
        levenshtein_max_distance = st.slider("Distance maximale", min_value=1, max_value=5, value=3)

        st.divider()
        st.subheader("Pretraitement")
        use_stemming = st.checkbox("Activer stemming", value=False)
        use_lemmatization = st.checkbox("Activer lemmatisation", value=False)

        st.divider()
        st.subheader("Affichage")
        display_columns = st.multiselect(
            "Colonnes des tableaux",
            options=ALL_TABLE_COLUMNS,
            default=DEFAULT_TABLE_COLUMNS,
        )
        graph_options = st.multiselect(
            "Graphiques a afficher",
            options=GRAPH_OPTIONS,
            default=GRAPH_OPTIONS[:3],
        )
        show_result_cards = st.checkbox("Afficher les cartes detaillees", value=True)
        use_correction = st.checkbox("Afficher les suggestions de correction", value=True)

    config = SearchConfig(
        selected_algorithms=selected_algorithms,
        top_k=top_k,
        boolean_operator=boolean_operator,
        preprocessing=PreprocessingConfig(
            use_stemming=use_stemming,
            use_lemmatization=use_lemmatization,
        ),
        bm25=BM25Config(k1=k1, b=b),
        ngram=NGramConfig(
            n=ngram_size,
            mode=ngram_mode_label,
            include_unigrams=include_unigrams,
        ),
        levenshtein_max_distance=levenshtein_max_distance,
    )
    return SidebarState(
        selected_columns=selected_columns,
        config=config,
        display_columns=display_columns,
        graph_options=graph_options,
        show_result_cards=show_result_cards,
        use_correction=use_correction,
    )
