from __future__ import annotations

import html

import streamlit as st

from src.core.models import SearchResult


def truncate(text: str, max_chars: int = 320) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def render_result_cards(results: list[SearchResult]) -> None:
    for result in results:
        details = " ".join(
            f"<span class='badge'>{html.escape(str(key))}: {html.escape(str(value))}</span>"
            for key, value in result.details.items()
            if value not in (None, "")
        )
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-title">#{result.rank} - {html.escape(result.product_name)}</div>
                <div>
                    <span class="badge">Algorithme: {html.escape(result.algorithm)}</span>
                    <span class="badge">Score: {result.score:.5f}</span>
                    <span class="badge">Pourcentage: {result.percentage:.2f}%</span>
                    <span class="badge">TF requete: {result.query_tf}</span>
                    <span class="badge">Mots: {result.document_word_count}</span>
                    <span class="badge">Caracteres: {result.document_char_count}</span>
                    <span class="badge">doc_id: {result.doc_id}</span>
                    {details}
                </div>
                <p>{html.escape(truncate(result.document))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
