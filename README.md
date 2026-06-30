# Netflix Prize Recommendation System

A competition-ready recommendation system for personalized content discovery using the Netflix Prize dataset. The project includes exploratory analysis, multiple recommender approaches, ranking evaluation, explainable recommendations, cold-start handling, and an interactive Streamlit dashboard.

The modeling pipeline is intentionally preserved as implemented: User Collaborative Filtering, Item Collaborative Filtering, SVD Matrix Factorization, and the Hybrid Recommender are not retrained on the full Netflix corpus. Experiments are performed on representative sampled artifacts, while full-dataset processing is demonstrated through a safe, chunked validation workflow.

# Live Demo 
https://netflix-recommendation-system-nu93omtbmahuwnbcx6fjje.streamlit.app/

## Problem Statement

Streaming platforms need to surface relevant movies from a large catalog while balancing accuracy, personalization, explainability, and operational feasibility. This project builds and evaluates recommendation approaches that can generate Top-K movie recommendations from sparse user-rating behavior.

## Dataset Description

The project uses the Netflix Prize dataset:

- Raw rating files: `data/raw/combined_data_1.txt` through `combined_data_4.txt`
- Movie metadata: `data/raw/movie_titles.csv`
- Processed experiment artifacts: `data/processed/`
- Generated recommendation and metric outputs: `outputs/`

Large raw files and generated parquet files are intentionally excluded from version control. Users should place the Netflix Prize files under `data/raw/` before reproducing the full pipeline.

## Architecture

```mermaid
flowchart TD
    A[Netflix Prize Dataset] --> B[Data Processing]
    B --> C[Exploratory Data Analysis]
    C --> D[Popularity Baseline]
    C --> E[User Collaborative Filtering]
    C --> F[Item Collaborative Filtering]
    C --> G[SVD Matrix Factorization]
    E --> H[Hybrid Recommender]
    F --> H
    G --> H
    H --> I[Top-K Recommendations]
    I --> J[Evaluation]
    I --> K[Explainability and Cold Start]
    J --> L[Streamlit Dashboard]
    K --> L
```

## Recommendation Approaches

- **Popularity baseline:** ranks globally popular movies as a simple benchmark and cold-start fallback.
- **User Collaborative Filtering:** recommends movies liked by users with similar rating behavior.
- **Item Collaborative Filtering:** recommends movies related to items the user or audience has rated similarly.
- **SVD Matrix Factorization:** learns latent user and movie factors for rating prediction.
- **Hybrid Recommender:** blends User CF, Item CF, and SVD signals into a combined recommendation score.

## Evaluation Methodology

The project evaluates both rating prediction and ranked recommendation quality. RMSE measures prediction error, while MAP@10, Precision@10, Recall@10, and NDCG@10 measure Top-K recommendation usefulness.

Current saved metrics:

| Metric | Score |
| --- | ---: |
| RMSE | 1.001587 |
| MAP@10 | 0.612397 |
| Precision@10 | 0.073468 |
| Recall@10 | 0.631322 |
| NDCG@10 | 0.617692 |

## Dashboard Features

The Streamlit dashboard in `dashboard/app.py` provides:

- Personalized recommendation views
- Similar content exploration
- Recommendation analysis
- Evaluation metrics
- Analytics summaries
- Explainability views
- Cold-start recommendation support

Run it with:

```bash
streamlit run dashboard/app.py
```

## Explainability Features

The project explains recommendations using model-specific evidence:

- User CF explanations identify similar users and their supporting ratings.
- Item CF explanations identify similar movies and similarity relationships.
- Hybrid recommendations expose contributing model scores.
- Dashboard views translate recommendation outputs into inspectable product signals.

## Cold Start Strategy

For users or content with limited interaction history, the system falls back to popularity-informed and metadata-aware recommendation behavior. This keeps the recommendation experience usable when collaborative signals are sparse or unavailable.

## Scalability Discussion

Model development was performed on a representative sample due to computational constraints while the full dataset was processed and validated successfully.

The repository demonstrates full-dataset readiness through `notebooks/09_Full_Dataset_Validation.ipynb`. That notebook streams all Netflix combined data files in chunks, computes dataset-level statistics, and writes `data/processed/netflix_full.parquet` when full validation is intentionally enabled. This validates the data engineering path without retraining User CF, Item CF, SVD, or Hybrid models on 100M ratings.

## Repository Structure

```text
project_root/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- ARCHITECTURE.md
|-- PROJECT_SUMMARY.md
|-- data/
|   |-- raw/
|   |-- processed/
|-- notebooks/
|   |-- 01_EDA.ipynb
|   |-- 02_Popularity.ipynb
|   |-- 03_User_CF.ipynb
|   |-- 04_Item_CF.ipynb
|   |-- 05_SVD.ipynb
|   |-- 06_Model_Comparison.ipynb
|   |-- 07_Evaluation.ipynb
|   |-- 08_Hybrid_Recommender.ipynb
|   |-- 09_Full_Dataset_Validation.ipynb
|   |-- 10_Cold_Start_and_Explainability.ipynb
|   |-- 99_Artifact_Sanity_Check.ipynb
|-- dashboard/
|   |-- app.py
|   |-- assets/
|-- reports/
|-- presentation/
|-- outputs/
|   |-- recommendations/
|   |-- metrics/
|   |-- figures/
|-- src/
|-- models/
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source venv/bin/activate
```

## Reproduction Steps

1. Download the Netflix Prize dataset and place the raw files in `data/raw/`.
2. Install dependencies from `requirements.txt`.
3. Run notebooks in order from `notebooks/01_EDA.ipynb` through `notebooks/08_Hybrid_Recommender.ipynb` to reproduce sampled development artifacts.
4. Run `notebooks/07_Evaluation.ipynb` to reproduce saved metrics.
5. Open `notebooks/09_Full_Dataset_Validation.ipynb` for the full-dataset validation workflow. Keep full validation disabled for quick review; enable it intentionally when processing all raw Netflix files.
6. Launch the dashboard with `streamlit run dashboard/app.py`.

## Competition Alignment

Mandatory requirements covered:

- EDA
- Recommendation model development
- Model comparison
- Recommendation generation
- Evaluation

Optional strengths covered:

- Explainability
- Cold-start strategy
- Interactive dashboard
- Hybrid recommendation system
- Deployment-ready Streamlit interface

## Future Improvements

- Add automated notebook smoke tests for artifact availability.
- Add CI checks for formatting and dependency installation.
- Package dashboard deployment instructions for Streamlit Community Cloud or another hosting target.
- Add model-card style documentation for assumptions, sampling, and fairness considerations.
- Extend ranking evaluation with diversity, novelty, and catalog coverage metrics.
