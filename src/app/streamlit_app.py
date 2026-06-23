from __future__ import annotations

import pandas as pd
import streamlit as st

from src.algorithms.bm25 import BM25Search
from src.algorithms.boolean import BooleanFilter
from src.algorithms.jaccard import JaccardSearch
from src.algorithms.ngram import NGramSearch
from src.algorithms.tfidf import TfidfSearch
from src.app.components.plots import (
    plot_best_result,
    plot_percentage_by_query_tf,
    plot_score_by_query_tf,
    plot_suggestion_metrics,
)
from src.app.components.result_cards import render_result_cards
from src.app.components.result_tables import (
    global_search_dataframe,
    pairwise_dataframe,
    search_results_to_dataframe,
    suggestions_dataframe,
)
from src.app.components.sidebar import GRAPH_OPTIONS, render_dataset_controls, render_search_controls
from src.comparison.comparison_service import AlgorithmComparisonService
from src.core.models import SearchResult
from src.core.preprocessing import TextPreprocessor
from src.correction.hybrid_ngram_levenshtein import NGramLevenshteinCorrector
from src.correction.levenshtein import LevenshteinCorrector
from src.correction.ngram_corrector import NGramCorrector
from src.data.loader import prepare_corpus, read_product_csv


CSS = """
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }
    .subtitle {
        color: #5b6472;
        margin-bottom: 1rem;
    }
    .metric-card {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px 14px;
        background: #ffffff;
    }
    .result-card {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
        background: #ffffff;
    }
    .result-title {
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 6px;
    }
    .badge {
        display: inline-block;
        border: 1px solid #d1d5db;
        border-radius: 999px;
        padding: 3px 8px;
        margin: 0 5px 5px 0;
        font-size: 0.78rem;
        background: #f9fafb;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def load_dataframe(path: str, max_rows: int) -> pd.DataFrame:
    return read_product_csv(path, max_rows=max_rows)


def build_document_algorithms(config, preprocessor: TextPreprocessor):
    algorithms = {}
    if "BM25" in config.selected_algorithms:
        algorithms["BM25"] = BM25Search(config.bm25, preprocessor)
    if "TF-IDF" in config.selected_algorithms:
        algorithms["TF-IDF"] = TfidfSearch(preprocessor)
    if "Jaccard" in config.selected_algorithms:
        algorithms["Jaccard"] = JaccardSearch(preprocessor)
    if "NGram" in config.selected_algorithms:
        algorithms["NGram"] = NGramSearch(config.ngram, preprocessor)
    return algorithms


def build_suggestion_algorithms(config, corpus: list[str]):
    algorithms = {}
    if "Levenshtein" in config.selected_algorithms:
        algorithms["Levenshtein"] = LevenshteinCorrector(config.levenshtein_max_distance).fit(corpus)
    if "NGram" in config.selected_algorithms:
        algorithms["NGram"] = NGramCorrector(config.ngram.n).fit(corpus)
    if "NGram + Levenshtein" in config.selected_algorithms:
        algorithms["NGram + Levenshtein"] = NGramLevenshteinCorrector(
            n=config.ngram.n,
            max_distance=config.levenshtein_max_distance,
        ).fit(corpus)
    return algorithms


def add_corrected_document_results(
    results_by_algorithm: dict[str, list[SearchResult]],
    selected_name: str,
    corrected_query: str,
    config,
    preprocessor: TextPreprocessor,
    prepared,
    allowed_doc_ids: set[int] | None,
) -> None:
    bm25 = BM25Search(config.bm25, preprocessor).fit(prepared.corpus, prepared.product_names)
    results_by_algorithm[selected_name] = bm25.rank(
        corrected_query,
        top_k=config.top_k,
        allowed_doc_ids=allowed_doc_ids,
        label=selected_name,
        query_used=corrected_query,
    )


def render_metric_cards(prepared, selected_columns: list[str], config) -> None:
    columns = st.columns(4)
    avg_words = round(sum(prepared.word_counts) / len(prepared.word_counts), 2) if prepared.word_counts else 0
    preprocessing = []
    if config.preprocessing.use_stemming:
        preprocessing.append("stemming")
    if config.preprocessing.use_lemmatization:
        preprocessing.append("lemmatisation")
    preprocessing_label = " + ".join(preprocessing) if preprocessing else "aucun"
    cards = [
        ("Documents", f"{len(prepared.corpus):,}"),
        ("Colonnes", str(len(selected_columns))),
        ("Mots/doc moyen", str(avg_words)),
        ("Pretraitement", preprocessing_label),
    ]
    for column, (label, value) in zip(columns, cards):
        with column:
            st.markdown(
                f"<div class='metric-card'><b>{label}</b><br>{value}</div>",
                unsafe_allow_html=True,
            )


def render_graphs(search_df: pd.DataFrame, suggestion_pairwise_df: pd.DataFrame, graph_options: list[str]) -> None:
    if not graph_options:
        return
    st.subheader("Graphiques")
    graph_cols = st.columns(2)
    graph_index = 0
    if GRAPH_OPTIONS[0] in graph_options:
        with graph_cols[graph_index % 2]:
            st.pyplot(plot_score_by_query_tf(search_df))
        graph_index += 1
    if GRAPH_OPTIONS[1] in graph_options:
        with graph_cols[graph_index % 2]:
            st.pyplot(plot_percentage_by_query_tf(search_df))
        graph_index += 1
    if GRAPH_OPTIONS[2] in graph_options:
        with graph_cols[graph_index % 2]:
            st.pyplot(plot_best_result(search_df))
        graph_index += 1
    if GRAPH_OPTIONS[3] in graph_options and not suggestion_pairwise_df.empty:
        with graph_cols[graph_index % 2]:
            st.pyplot(plot_suggestion_metrics(suggestion_pairwise_df))


def main() -> None:
    st.set_page_config(
        page_title="Moteur de recherche e-commerce",
        layout="wide",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<div class='main-title'>Moteur de recherche e-commerce</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>BM25, TF-IDF, Jaccard, N-Gram et corrections Levenshtein avec architecture separee.</div>",
        unsafe_allow_html=True,
    )

    dataset_controls = render_dataset_controls()
    try:
        raw_df = load_dataframe(dataset_controls.dataset_path, dataset_controls.max_rows)
    except Exception as exc:
        st.error(f"Impossible de lire le dataset: {exc}")
        st.stop()

    state = render_search_controls(raw_df)
    config = state.config
    if not state.selected_columns:
        st.warning("Choisis au moins une colonne pour construire le corpus.")
        st.stop()
    if not config.selected_algorithms:
        st.warning("Choisis au moins un algorithme.")
        st.stop()

    preprocessor = TextPreprocessor(config.preprocessing)
    prepared = prepare_corpus(raw_df, state.selected_columns, preprocessor.tokens)
    render_metric_cards(prepared, state.selected_columns, config)

    query = st.text_input("Requete utilisateur", value="slow cooker").strip()
    if not query:
        st.info("Saisis une requete pour lancer la recherche.")
        st.stop()

    allowed_doc_ids = None
    if config.boolean_operator != "NONE":
        allowed_doc_ids = BooleanFilter(preprocessor).fit(prepared.corpus).filter(query, config.boolean_operator)
        st.info(f"Filtre {config.boolean_operator}: {len(allowed_doc_ids)} document(s) gardes avant classement.")

    service = AlgorithmComparisonService()
    document_algorithms = build_document_algorithms(config, preprocessor)
    results_by_algorithm: dict[str, list[SearchResult]] = {}
    for name, algorithm in document_algorithms.items():
        fitted = algorithm.fit(prepared.corpus, prepared.product_names)
        results_by_algorithm[name] = fitted.rank(query, config.top_k, allowed_doc_ids=allowed_doc_ids)

    suggestion_algorithms = build_suggestion_algorithms(config, prepared.corpus)
    suggestion_comparison = None
    if state.use_correction and suggestion_algorithms:
        suggestion_comparison = service.compare_suggestion_algorithms(
            list(suggestion_algorithms.values()),
            query,
            min(config.top_k, 10),
        )

    if "Levenshtein" in suggestion_algorithms:
        corrected = suggestion_algorithms["Levenshtein"].correct_query(query)
        add_corrected_document_results(
            results_by_algorithm,
            "Levenshtein",
            corrected,
            config,
            preprocessor,
            prepared,
            allowed_doc_ids,
        )
    if "NGram + Levenshtein" in suggestion_algorithms:
        corrected = suggestion_algorithms["NGram + Levenshtein"].correct_query(query)
        add_corrected_document_results(
            results_by_algorithm,
            "NGram + Levenshtein",
            corrected,
            config,
            preprocessor,
            prepared,
            allowed_doc_ids,
        )

    search_comparison = service.build_search_comparison(results_by_algorithm, config.top_k)
    global_df = global_search_dataframe(search_comparison)
    if global_df.empty:
        st.warning("Aucun resultat avec score positif. Essaie une autre requete ou un filtre booleen plus large.")
        st.stop()

    st.subheader("Tableau global de comparaison")
    visible_columns = [column for column in state.display_columns if column in global_df.columns]
    st.dataframe(global_df[visible_columns] if visible_columns else global_df, use_container_width=True, height=320)

    search_pairwise_df = pairwise_dataframe(search_comparison)
    if not search_pairwise_df.empty:
        st.subheader("Metriques de comparaison documentaire")
        st.dataframe(search_pairwise_df, use_container_width=True, height=180)

    st.subheader("Tableaux separes par algorithme")
    algorithms = list(search_comparison.results_by_algorithm)
    for start in range(0, len(algorithms), 2):
        cols = st.columns(2)
        for index, algorithm_name in enumerate(algorithms[start : start + 2]):
            with cols[index]:
                st.markdown(f"**{algorithm_name}**")
                table_df = search_results_to_dataframe(search_comparison.results_by_algorithm[algorithm_name])
                visible = [column for column in state.display_columns if column in table_df.columns]
                st.dataframe(table_df[visible] if visible else table_df, use_container_width=True, height=260)

    suggestion_pairwise_df = pd.DataFrame()
    if suggestion_comparison is not None:
        st.subheader("Suggestions de correction")
        suggestions_df = suggestions_dataframe(suggestion_comparison)
        if not suggestions_df.empty:
            st.dataframe(suggestions_df, use_container_width=True, height=260)
        suggestion_pairwise_df = pairwise_dataframe(suggestion_comparison)
        if not suggestion_pairwise_df.empty:
            st.subheader("Comparaison des suggestions")
            st.dataframe(suggestion_pairwise_df, use_container_width=True, height=180)

    render_graphs(global_df, suggestion_pairwise_df, state.graph_options)

    if state.show_result_cards:
        st.subheader("Resultats detailles")
        selected_algorithm = st.selectbox("Algorithme a detailler", algorithms)
        render_result_cards(search_comparison.results_by_algorithm[selected_algorithm])


if __name__ == "__main__":
    main()
