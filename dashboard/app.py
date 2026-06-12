from __future__ import annotations

import base64
import html
import io
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
POSTER_CACHE_PATH = PROCESSED_DIR / "movie_posters_cache.json"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

PAGES = [
    "Home",
    "Discover",
    "Personalized Recommendations",
    "Similar Content",
    "Recommendation Analysis",
    "Explainability",
    "Analytics",
    "Evaluation",
]

MODEL_CONFIG = {
    "Hybrid": {
        "score": "hybrid_score",
        "label": "Hybrid",
        "accent": "#e50914",
        "copy": "Weighted blend of User CF, Item CF, and SVD signals.",
    },
    "User CF": {
        "score": "user_cf_score",
        "label": "User CF",
        "accent": "#2dd4bf",
        "copy": "Ranks movies liked by users with similar rating behavior.",
    },
    "Item CF": {
        "score": "item_cf_score",
        "label": "Item CF",
        "accent": "#f59e0b",
        "copy": "Ranks movies with similar audience-response patterns.",
    },
    "SVD": {
        "score": "svd_score",
        "label": "SVD",
        "accent": "#8b5cf6",
        "copy": "Ranks movies using latent preference factors.",
    },
}


st.set_page_config(
    page_title="Netflix AI Recommendation Platform",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)


def esc(value: object) -> str:
    if pd.isna(value):
        return ""
    return html.escape(str(value), quote=True)


def compact_number(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:.3f}"


def minmax(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0)
    spread = numeric.max() - numeric.min()
    if spread == 0:
        return pd.Series(np.zeros(len(numeric)), index=series.index)
    return (numeric - numeric.min()) / spread


def clean_year(value: object) -> str:
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return ""


def secret_value(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def poster_cache_key(title: object, year: object) -> str:
    normalized_title = re.sub(r"\s+", " ", str(title or "").strip().lower())
    normalized_year = clean_year(year) or "unknown"
    return f"{normalized_title}|{normalized_year}"


def get_poster_cache() -> dict[str, dict[str, object]]:
    if "poster_cache" not in st.session_state:
        try:
            with POSTER_CACHE_PATH.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            loaded = {}
        st.session_state.poster_cache = loaded if isinstance(loaded, dict) else {}
    return st.session_state.poster_cache


def save_poster_cache() -> None:
    try:
        POSTER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with POSTER_CACHE_PATH.open("w", encoding="utf-8") as handle:
            json.dump(st.session_state.poster_cache, handle, indent=2, sort_keys=True)
    except OSError:
        pass


def http_json(url: str, params: dict[str, object], headers: dict[str, str] | None = None) -> dict[str, object]:
    query = urlencode({key: value for key, value in params.items() if value not in ("", None)})
    request_headers = {"User-Agent": "Netflix-AI-Dashboard/1.0"}
    if headers:
        request_headers.update(headers)
    request = Request(f"{url}?{query}", headers=request_headers)
    with urlopen(request, timeout=4) as response:
        payload = response.read().decode("utf-8")
    data = json.loads(payload)
    return data if isinstance(data, dict) else {}


def fetch_tmdb_poster(title: str, year: str) -> str:
    api_key = secret_value("TMDB_API_KEY")
    bearer = secret_value("TMDB_READ_ACCESS_TOKEN")
    if not api_key and not bearer:
        return ""

    params: dict[str, object] = {
        "query": title,
        "include_adult": "false",
        "language": "en-US",
        "page": 1,
    }
    if api_key:
        params["api_key"] = api_key
    if year:
        params["year"] = year

    headers = {"Authorization": f"Bearer {bearer}"} if bearer else None
    data = http_json("https://api.themoviedb.org/3/search/movie", params, headers=headers)
    results = data.get("results", [])
    if not isinstance(results, list):
        return ""

    dated_results = []
    for item in results:
        if not isinstance(item, dict) or not item.get("poster_path"):
            continue
        release_year = str(item.get("release_date", ""))[:4]
        year_match = 1 if year and release_year == year else 0
        popularity = float(item.get("popularity") or 0)
        dated_results.append((year_match, popularity, str(item["poster_path"])))

    if not dated_results:
        return ""
    dated_results.sort(reverse=True)
    return TMDB_IMAGE_BASE_URL + dated_results[0][2]


def fetch_omdb_poster(title: str, year: str) -> str:
    api_key = secret_value("OMDB_API_KEY")
    if not api_key:
        return ""
    data = http_json(
        "https://www.omdbapi.com/",
        {"apikey": api_key, "t": title, "y": year, "type": "movie", "plot": "short", "r": "json"},
    )
    poster = str(data.get("Poster", ""))
    if poster and poster != "N/A":
        return poster
    return ""


def resolve_poster_url(title: object, year: object) -> str:
    title_text = str(title or "").strip()
    year_text = clean_year(year)
    if not title_text:
        return ""

    key = poster_cache_key(title_text, year_text)
    cache = get_poster_cache()
    cached = cache.get(key)
    if isinstance(cached, dict):
        return str(cached.get("poster_url") or "")

    if not any([secret_value("TMDB_API_KEY"), secret_value("TMDB_READ_ACCESS_TOKEN"), secret_value("OMDB_API_KEY")]):
        return ""

    poster_url = ""
    provider = "missing"
    had_error = False
    try:
        poster_url = fetch_tmdb_poster(title_text, year_text)
        provider = "tmdb" if poster_url else "missing"
    except Exception as exc:
        provider = f"tmdb_error:{exc.__class__.__name__}"
        had_error = True

    if not poster_url:
        try:
            poster_url = fetch_omdb_poster(title_text, year_text)
            provider = "omdb" if poster_url else provider
        except Exception as exc:
            provider = f"omdb_error:{exc.__class__.__name__}"
            had_error = True

    if had_error and not poster_url:
        return ""

    cache[key] = {
        "title": title_text,
        "year": year_text,
        "poster_url": poster_url,
        "provider": provider,
        "fetched_at": int(time.time()),
    }
    save_poster_cache()
    return poster_url


def merge_titles(frame: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "movie_id" not in result.columns:
        return result
    result["movie_id"] = pd.to_numeric(result["movie_id"], errors="coerce").astype("Int64")
    title_map = movies[["movie_id", "title", "year"]].copy()
    title_map["movie_id"] = pd.to_numeric(title_map["movie_id"], errors="coerce").astype("Int64")
    result = result.drop(columns=[col for col in ["title", "year"] if col in result.columns])
    result = result.merge(title_map, on="movie_id", how="left")
    result["title"] = result["title"].fillna("Movie " + result["movie_id"].astype(str))
    return result


@st.cache_data(show_spinner=False)
def hero_background() -> str:
    from PIL import Image, ImageDraw, ImageFilter

    width, height = 1400, 760
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)
    xx, yy = np.meshgrid(x, y)
    red = np.clip(1.15 - np.abs(xx - 0.18) * 3.2 - yy * 0.35, 0, 1)
    teal = np.clip(1.05 - np.abs(xx - 0.76) * 4.1 - np.abs(yy - 0.38) * 1.7, 0, 1)
    gold = np.clip(1.0 - np.abs(xx - 0.48) * 5.2 - np.abs(yy - 0.18) * 2.1, 0, 1)

    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[..., 0] = np.clip(10 + red * 175 + gold * 120, 0, 255)
    pixels[..., 1] = np.clip(9 + teal * 135 + gold * 70, 0, 255)
    pixels[..., 2] = np.clip(10 + teal * 115 + red * 26, 0, 255)

    image = Image.fromarray(pixels, "RGB").filter(ImageFilter.GaussianBlur(radius=5))
    draw = ImageDraw.Draw(image, "RGBA")
    for i in range(10):
        x0 = int(width * (0.06 + i * 0.09))
        draw.rectangle((x0, int(height * 0.08), x0 + 4, int(height * 0.92)), fill=(255, 255, 255, 14))
    draw.rectangle((0, 0, width, height), fill=(0, 0, 0, 48))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --red: #e50914;
            --teal: #2dd4bf;
            --gold: #f59e0b;
            --violet: #8b5cf6;
            --line: rgba(255,255,255,.12);
            --muted: #a7a7a7;
        }}
        .stApp {{
            background:
                radial-gradient(circle at 12% 0%, rgba(229,9,20,.18), transparent 30rem),
                linear-gradient(180deg, #070707 0%, #101010 52%, #070707 100%);
            color: #f8fafc;
            font-family: Inter, "Segoe UI", Arial, sans-serif;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1480px;
        }}
        section[data-testid="stSidebar"] {{
            background: #050505;
            border-right: 1px solid var(--line);
        }}
        h1, h2, h3 {{
            color: #ffffff;
            letter-spacing: 0;
        }}
        .hero {{
            min-height: 390px;
            display: flex;
            align-items: flex-end;
            padding: 3.2rem;
            margin-bottom: 1.5rem;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid var(--line);
            background:
                linear-gradient(90deg, rgba(0,0,0,.96) 0%, rgba(0,0,0,.72) 45%, rgba(0,0,0,.12) 100%),
                url("{hero_background()}");
            background-size: cover;
            background-position: center;
            box-shadow: 0 22px 70px rgba(0,0,0,.45);
        }}
        .hero h1 {{
            font-size: clamp(2.35rem, 5vw, 5.4rem);
            line-height: .95;
            max-width: 800px;
            margin: 0 0 .9rem 0;
            font-weight: 900;
        }}
        .hero p, .hero-small p {{
            color: #d4d4d8;
            max-width: 820px;
            font-size: 1.02rem;
            line-height: 1.65;
            margin: 0;
        }}
        .hero-small {{
            padding: 1.4rem 1.6rem;
            border-radius: 8px;
            border: 1px solid var(--line);
            background:
                linear-gradient(90deg, rgba(229,9,20,.18), transparent 62%),
                linear-gradient(180deg, rgba(255,255,255,.075), rgba(255,255,255,.025));
            margin-bottom: 1.2rem;
        }}
        .eyebrow {{
            color: #fca5a5;
            font-size: .78rem;
            font-weight: 800;
            letter-spacing: .12rem;
            text-transform: uppercase;
            margin-bottom: .45rem;
        }}
        .section-title {{
            font-size: 1.32rem;
            font-weight: 800;
            margin: 1.35rem 0 .75rem;
        }}
        .kpi-card, .movie-card, .signal-card, .insight-card {{
            background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.03));
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 14px 40px rgba(0,0,0,.24);
        }}
        .kpi-card {{ min-height: 132px; }}
        .kpi-label {{
            color: var(--muted);
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .08rem;
            font-weight: 800;
        }}
        .kpi-value {{
            color: #ffffff;
            font-size: 2rem;
            font-weight: 900;
            margin-top: .45rem;
        }}
        .kpi-note, .signal-copy, .insight-card p {{
            color: #cbd5e1;
            font-size: .92rem;
            line-height: 1.5;
        }}
        .movie-card {{
            min-height: 424px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform .18s ease, border-color .18s ease, background .18s ease;
            overflow: hidden;
        }}
        .movie-card:hover {{
            transform: translateY(-5px);
            border-color: rgba(229,9,20,.65);
            background: linear-gradient(180deg, rgba(255,255,255,.12), rgba(255,255,255,.04));
        }}
        .poster {{
            height: 270px;
            border-radius: 6px;
            display: flex;
            align-items: flex-end;
            padding: .75rem;
            margin-bottom: .75rem;
            position: relative;
            overflow: hidden;
            background-size: cover;
            background-position: center;
            box-shadow: inset 0 -74px 60px rgba(0,0,0,.78);
            transition: transform .2s ease, filter .2s ease;
        }}
        .movie-card:hover .poster {{
            transform: scale(1.015);
            filter: saturate(1.08) contrast(1.04);
        }}
        .poster::after {{
            content: "";
            position: absolute;
            inset: 0;
            border: 1px solid rgba(255,255,255,.12);
            border-radius: 6px;
            pointer-events: none;
        }}
        .poster-missing {{
            align-items: stretch;
            justify-content: space-between;
            text-align: left;
            flex-direction: column;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,.12), inset 0 -110px 80px rgba(0,0,0,.70);
        }}
        .poster-missing::before {{
            content: "";
            position: absolute;
            inset: -35% -45% auto auto;
            width: 150px;
            height: 150px;
            border-radius: 999px;
            background: rgba(255,255,255,.16);
            filter: blur(14px);
        }}
        .cover-top, .cover-bottom {{
            position: relative;
            z-index: 1;
        }}
        .cover-top {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: .55rem;
        }}
        .cover-brand, .cover-score {{
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,.22);
            background: rgba(0,0,0,.32);
            color: rgba(255,255,255,.88);
            font-size: .66rem;
            font-weight: 900;
            line-height: 1;
            padding: .34rem .45rem;
            letter-spacing: .06rem;
            text-transform: uppercase;
            backdrop-filter: blur(10px);
        }}
        .cover-score {{
            color: #d1fae5;
            letter-spacing: 0;
            white-space: nowrap;
        }}
        .cover-rule {{
            width: 34px;
            height: 3px;
            border-radius: 999px;
            background: rgba(255,255,255,.82);
            margin-bottom: .62rem;
        }}
        .cover-title {{
            color: #ffffff;
            font-size: clamp(1.15rem, 1.6vw, 1.55rem);
            font-weight: 950;
            line-height: 1.02;
            text-shadow: 0 2px 18px rgba(0,0,0,.62);
            overflow-wrap: anywhere;
        }}
        .cover-year {{
            color: rgba(255,255,255,.76);
            font-size: .78rem;
            font-weight: 800;
            margin-top: .5rem;
            letter-spacing: .08rem;
            text-transform: uppercase;
        }}
        .rank-pill, .score-pill {{
            display: inline-flex;
            border-radius: 999px;
            padding: .22rem .52rem;
            font-size: .75rem;
            font-weight: 800;
            border: 1px solid rgba(255,255,255,.16);
        }}
        .rank-pill {{
            color: #ffffff;
            background: rgba(229,9,20,.96);
        }}
        .score-pill {{
            color: #d1fae5;
            background: rgba(45,212,191,.14);
        }}
        .movie-title {{
            color: #ffffff;
            font-weight: 850;
            font-size: 1rem;
            line-height: 1.28;
            margin: .65rem 0 .35rem;
            min-height: 2.5rem;
        }}
        .movie-meta {{
            color: var(--muted);
            font-size: .82rem;
        }}
        .movie-actions {{
            margin-top: .62rem;
        }}
        .progress-track {{
            height: 8px;
            border-radius: 999px;
            background: rgba(255,255,255,.12);
            overflow: hidden;
            margin-top: .7rem;
        }}
        .progress-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--red), var(--gold), var(--teal));
        }}
        .detail-card {{
            background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.03));
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .9rem;
        }}
        .detail-layout {{
            display: grid;
            grid-template-columns: 138px 1fr;
            gap: 1rem;
            align-items: start;
        }}
        .detail-poster {{
            width: 138px;
            aspect-ratio: 2 / 3;
            border-radius: 6px;
            background-size: cover;
            background-position: center;
            border: 1px solid rgba(255,255,255,.14);
        }}
        .detail-poster.poster-missing {{
            display: flex;
            padding: .7rem;
        }}
        .detail-poster .cover-brand, .detail-poster .cover-score {{
            font-size: .54rem;
            padding: .26rem .34rem;
        }}
        .detail-poster .cover-title {{
            font-size: .9rem;
            line-height: 1.04;
        }}
        .detail-poster .cover-year {{
            font-size: .62rem;
        }}
        .detail-poster .cover-rule {{
            width: 25px;
            margin-bottom: .42rem;
        }}
        .detail-title {{
            color: #ffffff;
            font-size: 1.2rem;
            line-height: 1.25;
            font-weight: 900;
            margin: 0 0 .28rem;
        }}
        .detail-copy {{
            color: #d4d4d8;
            font-size: .9rem;
            line-height: 1.55;
            margin-top: .7rem;
        }}
        div[data-testid="stPopover"] button {{
            width: 100%;
            background: rgba(255,255,255,.08);
            color: #ffffff;
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 6px;
        }}
        @media (max-width: 760px) {{
            .detail-layout {{
                grid-template-columns: 1fr;
            }}
            .detail-poster {{
                width: min(180px, 100%);
            }}
        }}
        .signal-card {{ min-height: 190px; }}
        .signal-name {{
            color: #ffffff;
            font-weight: 850;
            font-size: 1.03rem;
            margin-bottom: .35rem;
        }}
        div[data-testid="stMetric"] {{
            background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.035));
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
        }}
        div[data-baseweb="select"] > div, input, textarea {{
            background-color: #111111 !important;
            color: #ffffff !important;
            border-color: rgba(255,255,255,.17) !important;
        }}
        .caption-muted {{
            color: var(--muted);
            font-size: .88rem;
            line-height: 1.5;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame]:
    movies = pd.read_csv(PROCESSED_DIR / "movies_master.csv")
    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="coerce").astype("Int64")
    movies["year"] = pd.to_numeric(movies["year"], errors="coerce")

    hybrid = merge_titles(pd.read_csv(PROCESSED_DIR / "hybrid_recommendations.csv"), movies)
    user_cf = merge_titles(pd.read_csv(PROCESSED_DIR / "user_cf_recommendations.csv"), movies)
    item_cf = merge_titles(pd.read_csv(PROCESSED_DIR / "item_cf_recommendations.csv"), movies)
    svd = merge_titles(pd.read_csv(PROCESSED_DIR / "svd_recommendations.csv"), movies)
    metrics = pd.read_csv(PROCESSED_DIR / "evaluation_metrics.csv")
    personalized_path = PROCESSED_DIR / "user_personalized_recommendations.csv"
    if personalized_path.exists():
        personalized = merge_titles(pd.read_csv(personalized_path), movies)
    else:
        personalized = pd.DataFrame(columns=["user_id", "movie_id", "user_cf_score", "title", "year"])

    if "user_cf_norm" not in hybrid:
        hybrid["user_cf_norm"] = minmax(hybrid["user_cf_score"])
    if "item_cf_norm" not in hybrid:
        hybrid["item_cf_norm"] = minmax(hybrid["item_cf_score"])
    if "svd_norm" not in hybrid:
        hybrid["svd_norm"] = minmax(hybrid["svd_score"])
    hybrid["hybrid_confidence"] = minmax(hybrid["hybrid_score"]) * 100

    frames = {"Hybrid": hybrid, "User CF": user_cf, "Item CF": item_cf, "SVD": svd}
    for name, frame in frames.items():
        score_col = MODEL_CONFIG[name]["score"]
        frame["score_norm"] = minmax(frame[score_col])
        frame["rank"] = frame[score_col].rank(ascending=False, method="first").astype(int)

    if not personalized.empty:
        personalized["user_id"] = pd.to_numeric(personalized["user_id"], errors="coerce").astype("Int64")
        personalized["movie_id"] = pd.to_numeric(personalized["movie_id"], errors="coerce").astype("Int64")
        personalized = personalized.sort_values(["user_id", "user_cf_score"], ascending=[True, False])
        personalized["rank"] = personalized.groupby("user_id").cumcount() + 1
        personalized["score_norm"] = personalized.groupby("user_id")["user_cf_score"].transform(minmax)

    return {
        "movies": movies,
        "hybrid": hybrid,
        "user_cf": user_cf,
        "item_cf": item_cf,
        "svd": svd,
        "metrics": metrics,
        "personalized": personalized,
    }


@st.cache_resource(show_spinner=False)
def load_similarity() -> pd.DataFrame:
    return pd.read_pickle(PROCESSED_DIR / "movie_similarity.pkl")


@st.cache_data(show_spinner=False)
def load_user_history(user_id: int) -> pd.DataFrame:
    try:
        history = pd.read_parquet(
            PROCESSED_DIR / "netflix_file1.parquet",
            columns=["user_id", "movie_id", "rating", "date"],
            filters=[("user_id", "==", int(user_id))],
        )
    except Exception:
        return pd.DataFrame(columns=["user_id", "movie_id", "rating", "date", "title", "year"])

    if history.empty:
        return history
    return merge_titles(history, MOVIES)


@st.cache_data(show_spinner=False)
def load_rating_summary() -> dict[str, object]:
    try:
        ratings = pd.read_parquet(PROCESSED_DIR / "netflix_file1.parquet")
    except Exception as exc:
        return {"error": str(exc)}

    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    rating_dist = (
        ratings["rating"].value_counts().sort_index().rename_axis("rating").reset_index(name="count")
    )
    monthly = (
        ratings.assign(month=ratings["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)
        .size()
        .rename(columns={"size": "ratings"})
        .tail(36)
    )
    top_movies = (
        ratings.groupby("movie_id", as_index=False)
        .agg(ratings=("rating", "size"), avg_rating=("rating", "mean"))
        .sort_values(["ratings", "avg_rating"], ascending=[False, False])
        .head(20)
    )
    user_activity = ratings.groupby("user_id").size().describe(percentiles=[.5, .75, .9, .95, .99]).to_dict()
    return {
        "ratings_count": int(len(ratings)),
        "users_count": int(ratings["user_id"].nunique()),
        "rated_movies": int(ratings["movie_id"].nunique()),
        "avg_rating": float(ratings["rating"].mean()),
        "rating_dist": rating_dist,
        "monthly": monthly,
        "top_movies": top_movies,
        "user_activity": user_activity,
    }


DATA = load_data()
MOVIES = DATA["movies"]
HYBRID = DATA["hybrid"]
USER_CF = DATA["user_cf"]
ITEM_CF = DATA["item_cf"]
SVD = DATA["svd"]
METRICS = DATA["metrics"]
PERSONALIZED = DATA["personalized"]


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc", family='Inter, "Segoe UI", Arial, sans-serif'),
        margin=dict(l=18, r=18, t=54, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")
    if height:
        fig.update_layout(height=height)
    return fig


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div>
                <div class="eyebrow">Netflix AI Platform</div>
                <h1>{esc(title)}</h1>
                <p>{esc(subtitle)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero_small(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-small">
            <div class="eyebrow">Recommendation Studio</div>
            <h2>{esc(title)}</h2>
            <p>{esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(label: str) -> None:
    st.markdown(f'<div class="section-title">{esc(label)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{esc(label)}</div>
            <div class="kpi-value">{esc(value)}</div>
            <div class="kpi-note">{esc(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def signal_card(name: str, value: str, copy: str, color: str) -> None:
    st.markdown(
        f"""
        <div class="signal-card" style="border-top:3px solid {color}">
            <div class="signal-name">{esc(name)}</div>
            <div class="kpi-value" style="font-size:1.55rem">{esc(value)}</div>
            <div class="signal-copy">{esc(copy)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def cover_palette(title: object, accent: str) -> tuple[str, str, str]:
    palettes = [
        ("#e50914", "#121212", "#2dd4bf"),
        ("#f59e0b", "#17110a", "#e50914"),
        ("#2dd4bf", "#071716", "#8b5cf6"),
        ("#8b5cf6", "#100b1f", "#f59e0b"),
        ("#ef4444", "#160909", "#38bdf8"),
        ("#22c55e", "#07140d", "#e50914"),
    ]
    seed = sum(ord(char) for char in str(title or "Netflix AI"))
    primary, base, secondary = palettes[seed % len(palettes)]
    if accent:
        primary = accent
    return primary, base, secondary


def score_text(score: float, score_label: str) -> str:
    if score_label == "Seed":
        return "Anchor"
    if abs(score) >= 100:
        return f"{score:.0f}"
    if abs(score) >= 10:
        return f"{score:.1f}"
    return f"{score:.2f}"


def score_badge_text(score: float, score_label: str) -> str:
    if score_label == "Seed":
        return "Seed Anchor"
    return f"{score_label} {score_text(score, score_label)}"


def fallback_cover_markup(title: object, year_text: str, score: float, score_label: str) -> str:
    return f"""
        <div class="cover-top">
            <span class="cover-brand">Netflix AI</span>
            <span class="cover-score">{esc(score_badge_text(score, score_label))}</span>
        </div>
        <div class="cover-bottom">
            <div class="cover-rule"></div>
            <div class="cover-title">{esc(title)}</div>
            <div class="cover-year">{esc(year_text)}</div>
        </div>
    """


def poster_style(title: object, year: object, accent: str) -> tuple[str, bool]:
    poster_url = resolve_poster_url(title, year)
    if poster_url:
        return (
            "background-image:"
            f"linear-gradient(180deg, rgba(0,0,0,.02), rgba(0,0,0,.12) 42%, rgba(0,0,0,.82)), url('{esc(poster_url)}');",
            True,
        )
    primary, base, secondary = cover_palette(title, accent)
    return (
        "background:"
        "linear-gradient(160deg, rgba(255,255,255,.18), rgba(255,255,255,0) 28%),"
        f"radial-gradient(circle at 18% 18%, {primary} 0, transparent 34%),"
        f"radial-gradient(circle at 88% 28%, {secondary} 0, transparent 30%),"
        f"linear-gradient(145deg, {base} 0%, #050505 58%, {primary} 145%),"
        "repeating-linear-gradient(90deg, rgba(255,255,255,.075) 0 1px, transparent 1px 22px);",
        False,
    )


def recommendation_explanation(row: pd.Series, score_col: str, score_label: str) -> str:
    title = row.get("title", "This title")
    if score_label == "Hybrid" and all(col in row for col in ["user_cf_norm", "item_cf_norm", "svd_norm"]):
        signals = [
            ("similar-viewer momentum", float(row.get("user_cf_norm", 0))),
            ("nearby-title audience overlap", float(row.get("item_cf_norm", 0))),
            ("latent taste fit", float(row.get("svd_norm", 0))),
        ]
        strongest = max(signals, key=lambda item: item[1])[0]
        return (
            f"{title} rises because the hybrid rank blends collaborative evidence, item similarity, "
            f"and matrix-factor taste signals, led by {strongest}."
        )
    if score_label == "User CF":
        return (
            f"{title} is recommended because users with similar rating behavior gave it strong enough support "
            "to move it near the top of this personalized list."
        )
    if score_label == "Item CF":
        return (
            f"{title} is recommended because its audience-response pattern is close to other high-signal movies "
            "in the item-neighborhood model."
        )
    if score_label == "SVD":
        return (
            f"{title} fits the latent preference factors learned from sparse Netflix ratings, making it a strong "
            "candidate beyond direct user or item overlap."
        )
    if score_label == "Seed":
        return f"{title} is the selected seed title. The explorer uses it as the anchor for nearby movie discovery."
    if score_col == "similarity":
        return (
            f"{title} sits close to the seed movie in the precomputed item similarity matrix, so viewers tended "
            "to rate both titles in related ways."
        )
    return f"{title} is surfaced by the active recommendation signal based on its score and rank."


def movie_card(row: pd.Series, rank: int, score_col: str, score_label: str, accent: str) -> str:
    title = row.get("title", f"Movie {row.get('movie_id', '')}")
    year = row.get("year", np.nan)
    year_text = clean_year(year) or "Unknown year"
    score = pd.to_numeric(row.get(score_col, 0), errors="coerce")
    score = 0 if pd.isna(score) else float(score)
    norm = pd.to_numeric(row.get("score_norm", np.nan), errors="coerce")
    if pd.isna(norm):
        norm = min(max(score, 0), 1)
    progress = max(4, min(100, float(norm) * 100))
    background, has_poster = poster_style(title, year, accent)
    poster_class = "poster" if has_poster else "poster poster-missing"
    poster_content = "" if has_poster else fallback_cover_markup(title, year_text, score, score_label)
    return f"""
    <div class="movie-card">
        <div>
            <div class="{poster_class}" style="{background}">{poster_content}</div>
            <span class="rank-pill">#{rank}</span>
            <div class="movie-title">{esc(title)}</div>
            <div class="movie-meta">{esc(year_text)} | Movie ID {esc(row.get("movie_id", ""))}</div>
        </div>
        <div>
            <span class="score-pill">{esc(score_label)} {score:.3f}</span>
            <div class="progress-track"><div class="progress-fill" style="width:{progress:.1f}%"></div></div>
        </div>
    </div>
    """


def movie_detail_card(row: pd.Series, rank: int, score_col: str, score_label: str, accent: str) -> str:
    title = row.get("title", f"Movie {row.get('movie_id', '')}")
    year = row.get("year", np.nan)
    year_text = clean_year(year) or "Unknown year"
    score = pd.to_numeric(row.get(score_col, 0), errors="coerce")
    score = 0 if pd.isna(score) else float(score)
    background, has_poster = poster_style(title, year, accent)
    poster_class = "detail-poster" if has_poster else "detail-poster poster-missing"
    poster_content = "" if has_poster else fallback_cover_markup(title, year_text, score, score_label)
    explanation = recommendation_explanation(row, score_col, score_label)
    return f"""
    <div class="detail-card">
        <div class="detail-layout">
            <div class="{poster_class}" style="{background}">{poster_content}</div>
            <div>
                <div class="eyebrow">Rank #{rank}</div>
                <div class="detail-title">{esc(title)}</div>
                <div class="movie-meta">{esc(year_text)} | Movie ID {esc(row.get("movie_id", ""))}</div>
                <p class="detail-copy"><b>{esc(score_label)} score:</b> {score:.4f}</p>
                <p class="detail-copy">{esc(explanation)}</p>
            </div>
        </div>
    </div>
    """


def render_movie_detail(row: pd.Series, rank: int, score_col: str, label: str, accent: str) -> None:
    if hasattr(st, "popover"):
        with st.popover("Details"):
            st.markdown(movie_detail_card(row, rank, score_col, label, accent), unsafe_allow_html=True)
    else:
        with st.expander("Details"):
            st.markdown(movie_detail_card(row, rank, score_col, label, accent), unsafe_allow_html=True)


def render_movie_grid(df: pd.DataFrame, score_col: str, label: str, accent: str, limit: int = 10) -> None:
    if df.empty:
        st.info("No matching recommendations found.")
        return
    rows = df.head(limit).reset_index(drop=True)
    columns = 5 if limit >= 5 else max(1, limit)
    cols = st.columns(columns)
    for idx, (_, row) in enumerate(rows.iterrows()):
        rank = int(row.get("rank", idx + 1))
        with cols[idx % columns]:
            st.markdown(movie_card(row, rank, score_col, label, accent), unsafe_allow_html=True)
            render_movie_detail(row, rank, score_col, label, accent)


def contribution_frame(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Signal": "User CF", "Normalized Contribution": float(row.get("user_cf_norm", 0)), "Raw Score": float(row.get("user_cf_score", 0))},
            {"Signal": "Item CF", "Normalized Contribution": float(row.get("item_cf_norm", 0)), "Raw Score": float(row.get("item_cf_score", 0))},
            {"Signal": "SVD", "Normalized Contribution": float(row.get("svd_norm", 0)), "Raw Score": float(row.get("svd_score", 0))},
            {"Signal": "Hybrid", "Normalized Contribution": float(row.get("hybrid_score", 0)), "Raw Score": float(row.get("hybrid_score", 0))},
        ]
    )


def narrative(row: pd.Series) -> str:
    user = float(row.get("user_cf_norm", 0))
    item = float(row.get("item_cf_norm", 0))
    svd = float(row.get("svd_norm", 0))
    strongest = max([("User CF", user), ("Item CF", item), ("SVD", svd)], key=lambda item_: item_[1])[0]
    reason = {
        "User CF": "similar viewers are the strongest signal",
        "Item CF": "item-to-item audience overlap is the strongest signal",
        "SVD": "latent taste factors are the strongest signal",
    }[strongest]
    return (
        f"{row.get('title', 'This movie')} is recommended because {reason}. "
        "The hybrid layer blends user-neighborhood evidence, movie-neighborhood evidence, "
        "and matrix factorization so one weak model does not dominate the final ranking."
    )


def get_year(movie_id: object) -> str:
    row = MOVIES[MOVIES["movie_id"].astype("Int64") == int(movie_id)]
    if row.empty or pd.isna(row.iloc[0]["year"]):
        return "Unknown"
    return str(int(row.iloc[0]["year"]))


def page_home() -> None:
    hero(
        "Netflix AI Recommendation Platform",
        "A portfolio-grade hybrid recommendation experience built on Netflix Prize data, combining User CF, Item CF, and SVD into explainable streaming-style discovery.",
    )
    sim = load_similarity()
    cols = st.columns(4)
    with cols[0]:
        kpi("Ratings Corpus", "24.1M", "Netflix Prize ratings in the processed parquet file.")
    with cols[1]:
        kpi("Movie Catalog", compact_number(len(MOVIES)), "Master title index available to the dashboard.")
    with cols[2]:
        kpi("Similarity Graph", f"{sim.shape[0]:,} x {sim.shape[1]:,}", "Precomputed item similarity matrix.")
    with cols[3]:
        kpi("Model Stack", "4", "User CF, Item CF, SVD, and Hybrid ranking.")

    section_title("Featured Hybrid Picks")
    render_movie_grid(HYBRID.sort_values("hybrid_score", ascending=False), "hybrid_score", "Hybrid", "#e50914", 5)

    section_title("Platform Story")
    left, middle, right = st.columns(3)
    with left:
        signal_card("Taste Neighborhoods", "User CF", "Finds people with overlapping rating behavior and surfaces movies that resonated with those viewers.", "#2dd4bf")
    with middle:
        signal_card("Content Adjacency", "Item CF", "Uses movie-to-movie rating similarity to build a familiar discovery path around a selected title.", "#f59e0b")
    with right:
        signal_card("Latent Preference Map", "SVD", "Compresses sparse ratings into hidden taste dimensions that help the platform generalize beyond direct overlaps.", "#8b5cf6")


def page_discover() -> None:
    hero_small("Movie Discovery", "Browse recommendation cards, search titles, switch model lenses, and inspect strong candidates.")
    model_name = st.segmented_control("Recommendation engine", list(MODEL_CONFIG.keys()), default="Hybrid")
    frame_map = {"Hybrid": HYBRID, "User CF": USER_CF, "Item CF": ITEM_CF, "SVD": SVD}
    config = MODEL_CONFIG[model_name]
    frame = frame_map[model_name]

    min_year = int(np.nanmin(MOVIES["year"]))
    max_year = int(np.nanmax(MOVIES["year"]))
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        query = st.text_input("Search by title", placeholder="Try American Beauty, Braveheart, Jaws...")
    with c2:
        years = st.slider("Release window", min_year, max_year, (min_year, max_year))
    with c3:
        limit = st.selectbox("Cards", [5, 10, 15, 20], index=1)

    filtered = frame.copy()
    if query:
        filtered = filtered[filtered["title"].str.contains(query, case=False, na=False)]
    filtered = filtered[filtered["year"].isna() | filtered["year"].between(years[0], years[1])]
    filtered = filtered.sort_values(config["score"], ascending=False)

    cols = st.columns(3)
    with cols[0]:
        kpi("Engine", model_name, config["copy"])
    with cols[1]:
        kpi("Visible Results", compact_number(len(filtered)), "Recommendations after filters.")
    with cols[2]:
        kpi("Top Score", compact_number(filtered[config["score"]].max() if not filtered.empty else None), config["label"])

    section_title("Recommendation Row")
    render_movie_grid(filtered, config["score"], config["label"], config["accent"], limit)

    if not filtered.empty:
        section_title("Movie Detail Panel")
        selected = st.selectbox("Select a recommendation", filtered["title"].tolist())
        row = filtered[filtered["title"] == selected].iloc[0]
        left, right = st.columns([1, 1.6])
        rank = int(row.get("rank", 1))
        with left:
            st.markdown(movie_card(row, rank, config["score"], config["label"], config["accent"]), unsafe_allow_html=True)
        with right:
            st.markdown(movie_detail_card(row, rank, config["score"], config["label"], config["accent"]), unsafe_allow_html=True)
            if model_name == "Hybrid":
                fig = px.bar(
                    contribution_frame(row).iloc[:3],
                    x="Signal",
                    y="Normalized Contribution",
                    color="Signal",
                    color_discrete_map={"User CF": "#2dd4bf", "Item CF": "#f59e0b", "SVD": "#8b5cf6"},
                    title="Why this title rose in the hybrid ranking",
                )
                st.plotly_chart(style_fig(fig, 330), width="stretch")


def page_personalized() -> None:
    hero_small(
        "Personalized Recommendations",
        "Enter a sampled Netflix user ID and view their top 20 User Collaborative Filtering recommendations.",
    )

    if PERSONALIZED.empty:
        st.error("Personalized recommendations file was not found.")
        st.caption("Run src/generate_personalized_user_cf.py to create data/processed/user_personalized_recommendations.csv.")
        return

    user_ids = PERSONALIZED["user_id"].dropna().astype(int).drop_duplicates().sort_values().tolist()
    default_user = int(user_ids[0])

    c1, c2 = st.columns([1.5, 2])
    with c1:
        entered_user = st.number_input(
            "Enter user_id",
            min_value=0,
            value=default_user,
            step=1,
            help="Only the 5,000 users from the User CF notebook sample have generated recommendations.",
        )
    with c2:
        picked_user = st.selectbox(
            "Or pick a sampled user",
            user_ids,
            index=0,
            format_func=lambda value: f"User {value}",
        )

    selected_user = int(entered_user)
    if selected_user not in set(user_ids):
        selected_user = int(picked_user)
        st.info(f"The entered user is not in sample_users, so showing sampled User {selected_user}.")

    user_recs = PERSONALIZED[PERSONALIZED["user_id"].astype(int) == selected_user].copy()
    user_recs = user_recs.sort_values("user_cf_score", ascending=False)

    with st.spinner("Loading user profile from Netflix ratings..."):
        history = load_user_history(selected_user)

    liked = pd.DataFrame()
    if not history.empty and "rating" in history:
        liked = history[history["rating"] >= 4].sort_values(["rating", "date"], ascending=[False, False]).head(10)

    cols = st.columns(4)
    with cols[0]:
        kpi("Selected User", str(selected_user), "From the notebook sample_users set.")
    with cols[1]:
        kpi("User CF Picks", compact_number(len(user_recs)), "Top recommendations generated for this user.")
    with cols[2]:
        kpi("Known Ratings", compact_number(len(history)), "Historical ratings found in netflix_file1.parquet.")
    with cols[3]:
        avg_rating = history["rating"].mean() if not history.empty and "rating" in history else None
        kpi("Avg Rating", compact_number(avg_rating), "Observed profile tendency.")

    section_title("Top Personalized Recommendations")
    render_movie_grid(user_recs, "user_cf_score", "User CF", "#2dd4bf", 20)

    section_title("Why These Recommendations")
    top_title = user_recs.iloc[0]["title"] if not user_recs.empty else "the top recommendation"
    if not liked.empty:
        liked_titles = ", ".join(liked["title"].head(3).astype(str).tolist())
        explanation = (
            f"User {selected_user} has high ratings for titles such as {liked_titles}. "
            f"The User CF engine finds users with similar rating patterns and recommends {top_title} "
            "because similar neighbors gave it strong ratings with enough support."
        )
    else:
        explanation = (
            f"The User CF engine recommends {top_title} for User {selected_user} by comparing this user's "
            "rating vector with similar sampled users, then scoring unwatched movies from the top neighbor set."
        )
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="eyebrow">User Collaborative Filtering Story</div>
            <h3>User {selected_user}</h3>
            <p>{esc(explanation)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1])
    with left:
        if not liked.empty:
            section_title("Previously Liked Movies")
            liked_display = liked[["title", "year", "rating", "date"]].copy()
            liked_display["year"] = liked_display["year"].apply(
                lambda value: "Unknown" if pd.isna(value) else str(int(float(value)))
            )
            st.dataframe(liked_display, hide_index=True, width="stretch")
        else:
            st.info("No high-rating history was available for this user in the local parquet slice.")

    with right:
        section_title("Recommendation Score Shape")
        fig = px.bar(
            user_recs.sort_values("user_cf_score", ascending=True),
            x="user_cf_score",
            y="title",
            orientation="h",
            color="user_cf_score",
            color_continuous_scale=["#0f172a", "#2dd4bf", "#e50914"],
            title="Top 20 User CF Scores",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 560), width="stretch")


def page_similar() -> None:
    hero_small("Similar Content Explorer", "Move from one title to nearby titles using the precomputed item similarity matrix.")
    sim = load_similarity()
    available = MOVIES[MOVIES["movie_id"].isin(sim.index)].sort_values("title")
    c1, c2 = st.columns([3, 1])
    with c1:
        title = st.selectbox("Search a movie", available["title"].tolist())
    with c2:
        top_k = st.slider("Similar titles", 5, 20, 10)

    seed = available[available["title"] == title].iloc[0]
    movie_id = int(seed["movie_id"])
    similar = sim.loc[movie_id].sort_values(ascending=False).drop(labels=[movie_id], errors="ignore").head(top_k)
    similar_df = pd.DataFrame({"movie_id": similar.index.astype(int), "similarity": similar.values})
    similar_df = merge_titles(similar_df, MOVIES)
    similar_df["score_norm"] = minmax(similar_df["similarity"])
    similar_df["rank"] = np.arange(1, len(similar_df) + 1)

    left, right = st.columns([1, 2])
    with left:
        seed_card = pd.Series({"movie_id": movie_id, "title": title, "year": seed["year"], "similarity": 1, "score_norm": 1})
        st.markdown(movie_card(seed_card, 1, "similarity", "Seed", "#e50914"), unsafe_allow_html=True)
        render_movie_detail(seed_card, 1, "similarity", "Seed", "#e50914")
    with right:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="eyebrow">Similarity Story</div>
                <h3>Because you explored {esc(title)}</h3>
                <p>The item-based recommender compares audience rating patterns. Higher similarity means viewers tended to rate the seed movie and the recommended movie in related ways.</p>
                <p>Strongest neighbor: <b>{esc(similar_df.iloc[0]["title"])}</b> with similarity <b>{similar_df.iloc[0]["similarity"]:.3f}</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_title("Similar Movie Carousel")
    render_movie_grid(similar_df, "similarity", "Similarity", "#f59e0b", top_k)

    fig = px.bar(
        similar_df.sort_values("similarity", ascending=True),
        x="similarity",
        y="title",
        orientation="h",
        color="similarity",
        color_continuous_scale=["#271313", "#e50914", "#f59e0b"],
        title="Visual Similarity Analysis",
    )
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig, 520), width="stretch")


def page_analysis() -> None:
    hero_small("Recommendation Analysis", "Dissect hybrid ranking quality by comparing model contributions and confidence.")
    title = st.selectbox("Select hybrid recommendation", HYBRID.sort_values("hybrid_score", ascending=False)["title"].tolist())
    row = HYBRID[HYBRID["title"] == title].iloc[0]
    dominant = contribution_frame(row).iloc[:3].sort_values("Normalized Contribution", ascending=False).iloc[0]

    cols = st.columns(4)
    with cols[0]:
        kpi("Hybrid Score", f"{float(row['hybrid_score']):.3f}", "Final blended ranking signal.")
    with cols[1]:
        kpi("Confidence", f"{float(row['hybrid_confidence']):.1f}%", "Scaled within this recommendation set.")
    with cols[2]:
        kpi("Release Year", get_year(row["movie_id"]), "Catalog metadata.")
    with cols[3]:
        kpi("Dominant Signal", dominant["Signal"], "Largest normalized contribution.")

    left, right = st.columns([1.4, 1])
    with left:
        fig = px.bar(
            contribution_frame(row),
            x="Signal",
            y="Normalized Contribution",
            color="Signal",
            color_discrete_map={"User CF": "#2dd4bf", "Item CF": "#f59e0b", "SVD": "#8b5cf6", "Hybrid": "#e50914"},
            title="Model Contribution Breakdown",
            text="Normalized Contribution",
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    with right:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=float(row["hybrid_confidence"]),
                number={"suffix": "%"},
                title={"text": "Recommendation Confidence"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e50914"},
                    "steps": [
                        {"range": [0, 35], "color": "rgba(148,163,184,.18)"},
                        {"range": [35, 70], "color": "rgba(245,158,11,.22)"},
                        {"range": [70, 100], "color": "rgba(45,212,191,.24)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_fig(gauge, 430), width="stretch")

    st.markdown(
        f"""
        <div class="insight-card">
            <div class="eyebrow">Recommendation Story</div>
            <h3>{esc(title)}</h3>
            <p>{esc(narrative(row))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_explainability() -> None:
    hero_small("Explainability", "Turn model output into recommendation reasoning: who liked it, what it resembles, and why the hybrid rank is credible.")
    title = st.selectbox("Explain recommendation", HYBRID.sort_values("hybrid_score", ascending=False)["title"].tolist())
    row = HYBRID[HYBRID["title"] == title].iloc[0]

    cols = st.columns(4)
    with cols[0]:
        signal_card("User-Based CF", f"{float(row['user_cf_norm']):.2f}", "Lifted when similar users liked related movies.", "#2dd4bf")
    with cols[1]:
        signal_card("Item-Based CF", f"{float(row['item_cf_norm']):.2f}", "Lifted when rating patterns resemble favored movies.", "#f59e0b")
    with cols[2]:
        signal_card("SVD", f"{float(row['svd_norm']):.2f}", "Estimates preference through latent taste dimensions.", "#8b5cf6")
    with cols[3]:
        signal_card("Hybrid", f"{float(row['hybrid_score']):.3f}", "Balances all signals into one production-ready score.", "#e50914")

    section_title("Recommendation Narrative")
    st.markdown(
        f"""
        <div class="insight-card">
            <h3>{esc(title)}</h3>
            <p>{esc(narrative(row))}</p>
            <p>For users, this becomes a transparent message: similar viewers liked it, related movies point toward it, and latent preferences support the match.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_title("Cold Start Strategy")
    c1, c2, c3 = st.columns(3)
    with c1:
        signal_card("New User", "Popular + Ask", "Start from globally strong titles and collect a few explicit likes.", "#e50914")
    with c2:
        signal_card("New Movie", "Metadata + Item Path", "Use early ratings and catalog metadata until similarity stabilizes.", "#f59e0b")
    with c3:
        signal_card("Sparse Profile", "SVD Backup", "Use latent factors to keep personalization useful with limited data.", "#8b5cf6")


def combined_scores() -> pd.DataFrame:
    pieces = []
    for name, frame in {"Hybrid": HYBRID, "User CF": USER_CF, "Item CF": ITEM_CF, "SVD": SVD}.items():
        score_col = MODEL_CONFIG[name]["score"]
        part = frame[["movie_id", "title", "year", score_col]].rename(columns={score_col: "score"}).copy()
        part["model"] = name
        part["score_norm"] = minmax(part["score"])
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def page_analytics() -> None:
    hero_small("Analytics Command Center", "Understand recommendation score behavior, model coverage, catalog popularity, and rating activity.")
    tabs = st.tabs(["Recommendation Scores", "Ratings Corpus", "Popularity"])
    combined = combined_scores()

    with tabs[0]:
        cols = st.columns(4)
        with cols[0]:
            kpi("Hybrid Candidates", compact_number(len(HYBRID)), "Final recommendations.")
        with cols[1]:
            kpi("Item CF Coverage", compact_number(len(ITEM_CF)), "Item-based candidates.")
        with cols[2]:
            kpi("SVD Coverage", compact_number(len(SVD)), "Latent-factor catalog.")
        with cols[3]:
            kpi("User CF Picks", compact_number(len(USER_CF)), "Nearest-neighbor picks.")

        fig = px.histogram(
            combined,
            x="score_norm",
            color="model",
            nbins=35,
            barmode="overlay",
            color_discrete_map={"Hybrid": "#e50914", "User CF": "#2dd4bf", "Item CF": "#f59e0b", "SVD": "#8b5cf6"},
            title="Normalized Recommendation Score Distributions",
        )
        fig.update_traces(opacity=.72)
        st.plotly_chart(style_fig(fig, 430), width="stretch")

        agreement = (
            combined.groupby("title", as_index=False)
            .agg(model_mentions=("model", "nunique"), avg_score=("score_norm", "mean"), best_score=("score_norm", "max"))
            .sort_values(["model_mentions", "best_score"], ascending=False)
            .head(15)
        )
        fig = px.scatter(
            agreement,
            x="avg_score",
            y="model_mentions",
            size="best_score",
            color="best_score",
            hover_name="title",
            color_continuous_scale=["#2dd4bf", "#f59e0b", "#e50914"],
            title="Cross-Model Agreement",
        )
        st.plotly_chart(style_fig(fig, 430), width="stretch")

    with tabs[1]:
        with st.spinner("Loading Netflix ratings analytics from parquet..."):
            summary = load_rating_summary()
        if "error" in summary:
            st.error("Ratings analytics could not be loaded in this environment.")
            st.caption(summary["error"])
        else:
            cols = st.columns(4)
            with cols[0]:
                kpi("Ratings", compact_number(summary["ratings_count"]), "Rows in netflix_file1.parquet.")
            with cols[1]:
                kpi("Users", compact_number(summary["users_count"]), "Unique users.")
            with cols[2]:
                kpi("Rated Movies", compact_number(summary["rated_movies"]), "Movies with ratings.")
            with cols[3]:
                kpi("Average Rating", f"{summary['avg_rating']:.2f}", "Mean observed rating.")

            fig = px.bar(summary["rating_dist"], x="rating", y="count", color="count", color_continuous_scale=["#111827", "#f59e0b", "#e50914"], title="Rating Distribution")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, 390), width="stretch")

            fig = px.area(summary["monthly"], x="month", y="ratings", title="Recent Rating Volume Trend", color_discrete_sequence=["#2dd4bf"])
            st.plotly_chart(style_fig(fig, 390), width="stretch")

    with tabs[2]:
        summary = load_rating_summary()
        if "error" in summary:
            st.error("Popularity analytics could not be loaded in this environment.")
        else:
            top_movies = merge_titles(summary["top_movies"], MOVIES)
            fig = px.bar(
                top_movies.sort_values("ratings", ascending=True).tail(15),
                x="ratings",
                y="title",
                orientation="h",
                color="avg_rating",
                color_continuous_scale=["#2dd4bf", "#f59e0b", "#e50914"],
                title="Most Rated Movies",
            )
            st.plotly_chart(style_fig(fig, 560), width="stretch")


def page_evaluation() -> None:
    hero_small("Evaluation Dashboard", "Present offline recommendation quality with polished KPI cards and metric comparison visuals.")
    notes = {
        "RMSE": "Prediction error; lower is better.",
        "MAP@10": "Ranking quality across the top 10.",
        "Precision@10": "Share of top-10 recommendations that are relevant.",
        "Recall@10": "Share of relevant titles recovered in top 10.",
        "NDCG@10": "Ranking gain with position sensitivity.",
    }
    cols = st.columns(len(METRICS))
    for idx, (_, row) in enumerate(METRICS.iterrows()):
        with cols[idx]:
            kpi(str(row["Metric"]), f"{float(row['Score']):.4f}", notes.get(str(row["Metric"]), "Evaluation metric."))

    fig = px.bar(
        METRICS,
        x="Metric",
        y="Score",
        color="Metric",
        color_discrete_sequence=["#e50914", "#2dd4bf", "#f59e0b", "#8b5cf6", "#ef4444"],
        title="Evaluation Metric Comparison",
        text="Score",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    st.plotly_chart(style_fig(fig, 440), width="stretch")

    ranking = METRICS[METRICS["Metric"] != "RMSE"]
    radar = go.Figure()
    radar.add_trace(
        go.Scatterpolar(
            r=ranking["Score"].tolist() + [ranking["Score"].iloc[0]],
            theta=ranking["Metric"].tolist() + [ranking["Metric"].iloc[0]],
            fill="toself",
            line_color="#e50914",
            name="Top-K Quality",
        )
    )
    radar.update_layout(title="Top-K Ranking Quality Profile", polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    st.plotly_chart(style_fig(radar, 460), width="stretch")


def render_sidebar() -> str:
    st.sidebar.markdown(
        """
        <div style="padding:.5rem 0 1rem">
            <div class="eyebrow">Streaming Intelligence</div>
            <h2 style="margin:0;color:white">Netflix AI</h2>
            <p class="caption-muted">Hybrid recommendations, similarity search, explainability, and evaluation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Navigation", PAGES)
    st.sidebar.caption("Uses your existing processed artifacts. Recommendation algorithms are preserved.")
    return page


inject_css()
selected_page = render_sidebar()

if selected_page == "Home":
    page_home()
elif selected_page == "Discover":
    page_discover()
elif selected_page == "Personalized Recommendations":
    page_personalized()
elif selected_page == "Similar Content":
    page_similar()
elif selected_page == "Recommendation Analysis":
    page_analysis()
elif selected_page == "Explainability":
    page_explainability()
elif selected_page == "Analytics":
    page_analytics()
elif selected_page == "Evaluation":
    page_evaluation()
