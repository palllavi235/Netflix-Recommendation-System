# Project Summary

## Dataset

This project uses the Netflix Prize dataset, including four raw combined rating files and movie-title metadata. Ratings are transformed into processed artifacts under `data/processed/` for recommender development and evaluation. Large raw files and full parquet exports are excluded from Git tracking so the repository remains usable.

## Models

The recommendation system includes:

- Popularity baseline
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- SVD Matrix Factorization
- Hybrid Recommender

The model logic is preserved from the working project. The repository polish work focuses on documentation, reproducibility, structure, and scalability communication rather than accuracy changes.

## Pipeline

1. Load Netflix ratings and movie metadata.
2. Perform exploratory analysis on rating behavior, user activity, movie popularity, and sparsity.
3. Build baseline and collaborative filtering recommenders.
4. Train SVD on representative sampled data.
5. Blend model outputs through the hybrid recommender.
6. Generate Top-K recommendation artifacts.
7. Evaluate prediction and ranking quality.
8. Serve outputs through the Streamlit dashboard.

## Evaluation

The project evaluates both prediction and ranking performance:

| Metric | Score |
| --- | ---: |
| RMSE | 1.001587 |
| MAP@10 | 0.612397 |
| Precision@10 | 0.073468 |
| Recall@10 | 0.631322 |
| NDCG@10 | 0.617692 |

## Dashboard

The dashboard provides a recruiter- and judge-friendly interface for exploring recommendation results. It includes personalized recommendation views, similar content discovery, recommendation analysis, explainability, analytics, and evaluation summaries.

## Key Results

- The project covers the full recommender-system workflow from EDA to model comparison and dashboard delivery.
- Hybrid recommendations combine User CF, Item CF, and SVD signals.
- Ranking metrics are persisted in `outputs/metrics/evaluation_metrics.csv`.
- Recommendation outputs are persisted under `outputs/recommendations/`.
- Explainability and cold-start strategies are documented and surfaced in the dashboard.

## Scalability

Full-dataset processing is handled separately from laptop-scale model experimentation. `notebooks/09_Full_Dataset_Validation.ipynb` demonstrates chunked processing of all Netflix files and can write `data/processed/netflix_full.parquet` without retraining the recommendation models.

Model development was performed on a representative sample due to computational constraints while the full dataset was processed and validated successfully.
