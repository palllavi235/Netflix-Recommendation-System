# Architecture

## Reference Flow

```text
Netflix Dataset
|
v
Data Processing
|
v
EDA
|
v
User CF
|
v
Item CF
|
v
SVD
|
v
Hybrid Recommender
|
v
Top-K Recommendations
|
v
Evaluation
|
v
Dashboard
```

## End-to-End Flow

```mermaid
flowchart TD
    A[Netflix Dataset] --> B[Data Processing]
    B --> C[EDA]
    C --> D[User CF]
    C --> E[Item CF]
    C --> F[SVD]
    D --> G[Hybrid Recommender]
    E --> G
    F --> G
    G --> H[Top-K Recommendations]
    H --> I[Evaluation]
    H --> J[Dashboard]
    I --> J
```

## Components

| Component | Purpose | Main Artifacts |
| --- | --- | --- |
| Raw data | Netflix Prize ratings and metadata | `data/raw/` |
| Processing | Parse, merge, sample, and persist rating artifacts | `data/processed/` |
| EDA | Understand rating distribution, user activity, movie popularity, and sparsity | `notebooks/01_EDA.ipynb` |
| Popularity | Baseline recommender and cold-start fallback | `notebooks/02_Popularity.ipynb` |
| User CF | User-neighborhood recommendations | `notebooks/03_User_CF.ipynb` |
| Item CF | Item-neighborhood recommendations | `notebooks/04_Item_CF.ipynb` |
| SVD | Latent factor rating prediction | `notebooks/05_SVD.ipynb` |
| Comparison | Compare recommendation approaches | `notebooks/06_Model_Comparison.ipynb` |
| Evaluation | Compute RMSE and Top-K ranking metrics | `notebooks/07_Evaluation.ipynb` |
| Hybrid | Blend recommender signals into final recommendations | `notebooks/08_Hybrid_Recommender.ipynb` |
| Full validation | Stream all raw Netflix files without retraining models | `notebooks/09_Full_Dataset_Validation.ipynb` |
| Dashboard | Interactive exploration and presentation interface | `dashboard/app.py` |

## Scalability Boundary

The full Netflix Prize dataset is processed through chunked parsing and parquet writing. Expensive recommender training remains on representative sampled data to avoid laptop memory pressure and to preserve the working recommendation outputs.

The full validation notebook is intentionally separate from model-development notebooks. It proves that the data engineering workflow can handle all raw files while preventing accidental full-corpus retraining of User CF, Item CF, SVD, or Hybrid models.
