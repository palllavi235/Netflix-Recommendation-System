from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "user_personalized_recommendations.csv"

MIN_USER_RATINGS = 100
MIN_MOVIE_RATINGS = 500
SAMPLE_SIZE = 5000
RANDOM_STATE = 42
NEIGHBOR_COUNT = 50
MIN_SUPPORT = 3
TOP_K = 20


def build_sample_users() -> pd.DataFrame:
    ratings = pd.read_parquet(PROCESSED_DIR / "netflix_file1.parquet")

    user_counts = ratings["user_id"].value_counts()
    active_users = user_counts[user_counts >= MIN_USER_RATINGS].index
    ratings = ratings[ratings["user_id"].isin(active_users)]

    movie_counts = ratings["movie_id"].value_counts()
    popular_movies = movie_counts[movie_counts >= MIN_MOVIE_RATINGS].index
    ratings = ratings[ratings["movie_id"].isin(popular_movies)]

    user_movie_matrix = ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating",
    )

    return user_movie_matrix.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)


def score_user(
    target_position: int,
    sample_users: pd.DataFrame,
    user_similarity: np.ndarray,
) -> list[tuple[int, int, float]]:
    user_ids = sample_users.index.to_numpy()
    movie_ids = sample_users.columns.to_numpy()
    target_user_id = int(user_ids[target_position])

    similarities = user_similarity[target_position].copy()
    similarities[target_position] = -np.inf
    neighbor_positions = np.argsort(similarities)[::-1][:NEIGHBOR_COUNT]
    neighbor_weights = similarities[neighbor_positions]

    neighbor_ratings = sample_users.iloc[neighbor_positions].to_numpy(dtype=float)
    rated_mask = ~np.isnan(neighbor_ratings)

    support = rated_mask.sum(axis=0)
    weighted_sum = np.nansum(neighbor_ratings * neighbor_weights[:, None], axis=0)
    similarity_sum = (rated_mask * neighbor_weights[:, None]).sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        predicted_rating = weighted_sum / similarity_sum
        final_scores = predicted_rating * np.log1p(support)

    target_rated = ~sample_users.iloc[target_position].isna().to_numpy()
    invalid = target_rated | (support < MIN_SUPPORT) | (similarity_sum <= 0) | ~np.isfinite(final_scores)
    final_scores[invalid] = -np.inf

    valid_count = int(np.isfinite(final_scores).sum())
    if valid_count == 0:
        return []

    top_count = min(TOP_K, valid_count)
    top_positions = np.argpartition(final_scores, -top_count)[-top_count:]
    top_positions = top_positions[np.argsort(final_scores[top_positions])[::-1]]

    return [
        (target_user_id, int(movie_ids[movie_position]), float(final_scores[movie_position]))
        for movie_position in top_positions
    ]


def generate_recommendations() -> pd.DataFrame:
    sample_users = build_sample_users()
    sample_users_filled = sample_users.fillna(0)
    user_similarity = cosine_similarity(sample_users_filled)

    rows: list[tuple[int, int, float]] = []
    for target_position in range(len(sample_users)):
        rows.extend(score_user(target_position, sample_users, user_similarity))

    return pd.DataFrame(rows, columns=["user_id", "movie_id", "user_cf_score"])


def main() -> None:
    recommendations = generate_recommendations()
    recommendations.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(recommendations):,} rows to {OUTPUT_PATH}")
    print(f"Users covered: {recommendations['user_id'].nunique():,}")
    print(recommendations.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
