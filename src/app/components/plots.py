from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_score_by_query_tf(search_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if search_df.empty:
        return fig
    for algorithm in search_df["algorithm"].dropna().unique():
        subset = search_df[search_df["algorithm"] == algorithm].sort_values(["query_tf", "rank"])
        ax.plot(subset["query_tf"], subset["score"], label=algorithm)
    ax.set_title("Score selon le TF de la requete")
    ax.set_xlabel("TF de la requete dans le document")
    ax.set_ylabel("Score")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_percentage_by_query_tf(search_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if search_df.empty:
        return fig
    for algorithm in search_df["algorithm"].dropna().unique():
        subset = search_df[search_df["algorithm"] == algorithm].sort_values(["query_tf", "rank"])
        ax.plot(subset["query_tf"], subset["percentage"], label=algorithm)
    ax.set_title("Pourcentage normalise selon le TF de la requete")
    ax.set_xlabel("TF de la requete dans le document")
    ax.set_ylabel("Pourcentage")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_best_result(search_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if search_df.empty:
        return fig
    best = search_df[search_df["rank"] == 1].sort_values("percentage")
    ax.barh(best["algorithm"], best["percentage"])
    ax.set_title("Meilleur resultat par algorithme")
    ax.set_xlabel("Pourcentage")
    ax.set_ylabel("Algorithme")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_suggestion_metrics(pairwise_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if pairwise_df.empty:
        return fig
    metric_columns = [
        column
        for column in ["overlap_at_k", "average_similarity", "mrr_left_to_right", "mrr_right_to_left"]
        if column in pairwise_df.columns
    ]
    pairwise_df.set_index("comparison")[metric_columns].plot(kind="bar", ax=ax)
    ax.set_title("Comparaison des suggestions")
    ax.set_ylabel("Valeur")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig
