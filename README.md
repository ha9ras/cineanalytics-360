# CineAnalytics 360

A Big Data movie and TV analytics platform powered by an **Apache Spark (PySpark)** Medallion pipeline, an interactive **5-tab Streamlit** dashboard, and an **ensemble AI movie recommender** trained on **GroupLens MovieLens 32M** and **IMDb** metadata.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/Data%20Pipeline-PySpark-E25A1C?logo=apachespark&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Dashboard & Benchmark Previews

### Interactive AI Movie Recommender (Tab 5)
![CineAnalytics 360 AI Movie Recommender](docs-assets/dashboard-ai-recommender.png)

### Model Benchmarks & Catalog Analytics
| Held-Out Test Benchmarks (`4,500` Unseen Users) | Recommender Catalog Distribution (`16,034` Movies) |
| :---: | :---: |
| ![Recommender Benchmarks](docs-assets/recommender-benchmarks.png) | ![Catalog Analytics](docs-assets/catalog-analytics.png) |

---

## Demo Walkthrough

1. **Data Preparation:** Inspect the staged PySpark IMDb filtering funnel and TV episode-to-series aggregation counts.
2. **Movie Overview:** Filter movies by release year and primary genre to explore trends, ratings, and vote distributions.
3. **TV Series:** Compare series-level ratings, episode counts, and runtimes aggregated to one row per show.
4. **Feature Relationships:** Explore missing-value audits, numeric summaries, runtime extremes, and the interactive Spearman correlation heatmap.
5. **AI Movie Recommender:** Pick 10 favorite movies (or click a preset taste profile such as *Sci-Fi Mind-Benders*) and click **Get AI Recommendations** to receive ranked matches with **AI Like Probability**, **Taste Match**, and **"Because You Liked"** explanations.

---

## Key Features

### 1. PySpark Medallion Data Pipeline (`pipeline/`, `src/`)
- **Bronze Layer (`src/ingest.py`):** Reads IMDb non-commercial TSV archives (`title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.episode.tsv.gz`) into partitioned Parquet tables.
- **Silver Layer (`src/preprocessing.py`, `src/preprocessing_tv.py`):** Cleans schemas, filters movies, and aggregates episode-level TV data to **one row per parent TV series**.
- **Gold Layer (`src/analysis.py`):** Generates descriptive movie and TV analytics Parquet tables consumed directly by the dashboard and recommender feature pipeline.

### 2. Interactive 5-Tab Streamlit Dashboard (`dashboard/`)
- **Data Preparation:** Staged movie filtering funnel and TV episode-to-series aggregation summaries.
- **Movie Overview:** Release trends, rating & vote distributions, and genre breakdowns filtered by year range and primary genre.
- **TV Series:** Series-level ratings, season/episode summaries, and runtime insights.
- **Feature Relationships:** Numeric summaries, missing-value counts, runtime extremes, and an interactive Spearman correlation heatmap.
- **AI Movie Recommender:** Interactive preference-based movie recommendation engine powered by the trained ensemble model bundled in `models/recommender/`.

### 3. AI Movie Recommender (`src/recommender_*.py`, `models/recommender/`)
Trained on **GroupLens MovieLens 32M + IMDb Gold `movie_analysis`** to predict binary user preference (`liked = 1` if rating ≥ 3.5 else `0`) given **10 liked seed movies**.

- **Catalog size:** `16,034` movies
- **Features:** `38` engineered features + `64`-dimensional SVD latent representations
- **Split strategy:** User-disjoint **70% Train / 15% Validation / 15% Test** (`21,000` / `4,500` / `4,500` users; `162,673` held-out test examples)
- **Winning model:** `Ensemble_HGB_GBT_MLP_LR` (weighted probability blend: HGB `0.45`, MLP `0.40`, LogisticRegression `0.10`, GBT `0.05`)

#### Held-Out Test Benchmarks (`4,500` unseen users)

| Model | Test F1 | Precision@10 | NDCG@10 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DummyMajority` | 0.7876 | 0.6382 | 0.6444 | 0.5000 | 0.6496 |
| `LogisticRegression` | 0.8120 | 0.8086 | 0.8338 | 0.7481 | 0.8260 |
| `GBTClassifier` | 0.8132 | 0.8102 | 0.8383 | 0.7512 | 0.8307 |
| `HistGradientBoosting` | 0.8139 | 0.8123 | 0.8409 | 0.7550 | 0.8337 |
| `MLPClassifier` | 0.8140 | 0.8106 | 0.8382 | 0.7556 | 0.8337 |
| **`Ensemble_HGB_GBT_MLP_LR` (Winner)** | **0.8148** | **0.8148** | **0.8428** | **0.7576** | **0.8357** |

---

## Project Structure

```text
cineanalytics-360/
├── pipeline/
│   ├── config.py                    # Pipeline stage paths & Spark settings
│   └── run.py                       # CLI orchestrator (--all / --stage ingest|preprocess|analysis)
├── src/
│   ├── ingest.py                    # IMDb TSV -> Bronze Parquet
│   ├── preprocessing.py             # Movie cleaning -> Silver Parquet
│   ├── preprocessing_tv.py          # TV episode-to-series aggregation -> Silver Parquet
│   ├── analysis.py                  # Descriptive aggregations -> Gold Parquet
│   ├── recommender_data.py          # MovieLens 32M + IMDb catalog builder
│   ├── recommender_features.py      # 38-feature engineering & 64-dim SVD representations
│   ├── recommender_train.py         # Multi-model training, tuning & ensemble selection
│   └── recommender_inference.py     # Real-time scoring & top-N recommendation API
├── dashboard/
│   ├── app.py                       # Streamlit entry point & global sidebar filters
│   ├── config.py                    # Gold Parquet & model paths
│   └── tabs/
│       ├── preprocessing.py         # Tab 1: Data Preparation
│       ├── overview.py              # Tab 2: Movie Overview
│       ├── tv_analysis.py           # Tab 3: TV Series
│       ├── feature_analysis.py      # Tab 4: Feature Relationships
│       └── ai_recommender.py        # Tab 5: AI Movie Recommender
├── models/recommender/              # Pretrained ensemble bundle, representations, catalog & metrics.json
├── notebooks/
│   └── movie_data_analysis.ipynb    # Exploratory analysis notebook
├── scripts/
│   ├── download_imdb_data.py        # Official IMDb non-commercial dataset downloader
│   ├── download_movielens_data.py   # MovieLens 32M downloader
│   ├── notebook_utils.py            # Shared notebook helpers
│   └── test_recommender.py          # Recommender inference & sanity tests
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- **Python 3.11+**
- **Java 17+** (required for PySpark)

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Download IMDb Source Data & Run the Pipeline
```bash
# Preview downloads
python scripts/download_imdb_data.py --dry-run

# Fetch IMDb TSV files into data/imdb/
python scripts/download_imdb_data.py

# Build Bronze, Silver, and Gold Parquet tables
python pipeline/run.py --all
```

### 3. Launch the Dashboard
```bash
streamlit run dashboard/app.py
```

### 4. Test or Retrain the AI Recommender *(Optional)*
The pretrained ensemble and `catalog.parquet` are already included in `models/recommender/`.
```bash
# Run recommender verification tests
python scripts/test_recommender.py

# Retrain from scratch (downloads MovieLens 32M)
python scripts/download_movielens_data.py
python src/recommender_train.py
```

---

## Dataset Attribution

- **IMDb Non-Commercial Datasets:** [developer.imdb.com/non-commercial-datasets](https://developer.imdb.com/non-commercial-datasets/) — *"Information courtesy of IMDb (https://www.imdb.com). Used with permission."*
- **MovieLens 32M Dataset:** GroupLens Research ([grouplens.org/datasets/movielens](https://grouplens.org/datasets/movielens/)).

*(Raw IMDb and MovieLens datasets are excluded from Git via `.gitignore`; please observe each dataset provider's terms of use.)*

---

## License

This project is licensed under the [MIT License](LICENSE).
