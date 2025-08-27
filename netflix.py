import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = "netflix_titles.csv"
NGRAM = (1, 2)
MIN_DF = 2
MAX_FEATURES = 100_000
STOP_WORDS = "english"
RANDOM_SEED = 42

def read_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    use_cols = ["show_id","type","title","director","cast","country","release_year","listed_in","description"]
    for c in use_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in CSV")
    df = df[use_cols].copy()
    df.fillna({"director":"","cast":"","country":"","listed_in":"","description":""}, inplace=True)
    df["title_clean"] = df["title"].str.replace(r"\s+", " ", regex=True).str.strip()
    return df

def build_text_soup(row: pd.Series) -> str:
    parts = [
        row["title_clean"],
        row["description"],
        row["listed_in"], row["listed_in"],
        row["cast"],
        row["director"],
        row["type"],
        str(row["release_year"]),
        row["country"]
    ]
    text = " ".join(p.lower() for p in parts if isinstance(p, str))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_vectorizer():
    return TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=NGRAM, min_df=MIN_DF, max_features=MAX_FEATURES)

class NetflixRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True).copy()
        self.df["soup"] = self.df.apply(build_text_soup, axis=1)
        self.vectorizer = build_vectorizer()
        self.tfidf = self.vectorizer.fit_transform(self.df["soup"])
        self.title_to_idx = {t.lower(): i for i, t in enumerate(self.df["title_clean"])}

    def _safe_index(self, title: str):
        key = title.strip().lower()
        if key in self.title_to_idx:
            return self.title_to_idx[key]
        hits = self.df[self.df["title_clean"].str.lower().str.contains(re.escape(key), na=False)]
        if not hits.empty:
            return int(hits.index[0])
        raise KeyError(f"Title not found: '{title}'")

    def _scores_from_vector(self, query_vec) -> np.ndarray:
        sims = cosine_similarity(query_vec, self.tfidf)[0]
        return sims

    def recommend_by_title(self, title: str, n: int = 10, exclude_self: bool = True) -> pd.DataFrame:
        idx = self._safe_index(title)
        query_vec = self.tfidf[idx]
        sims = self._scores_from_vector(query_vec)
        order = np.argsort(-sims)
        if exclude_self:
            order = order[order != idx]
        top_idx = order[:n]
        out = self.df.loc[top_idx, ["title","type","listed_in","release_year","description"]].copy()
        out["score"] = sims[top_idx]
        return out.reset_index(drop=True)

    def recommend_for_user(self, liked_titles, n: int = 10) -> pd.DataFrame:
        if not liked_titles:
            raise ValueError("liked_titles cannot be empty")
        indices = []
        weights = []
        for t in liked_titles:
            if isinstance(t, (list, tuple)) and len(t) == 2:
                title, w = t[0], float(t[1])
            else:
                title, w = t, 1.0
            try:
                idx = self._safe_index(title)
                indices.append(idx)
                weights.append(w)
            except KeyError:
                continue
        if not indices:
            raise KeyError("None of the liked titles were found in the dataset.")
        vec = None
        total_w = sum(weights)
        for idx, w in zip(indices, weights):
            v = self.tfidf[idx]
            v = v.multiply(w / total_w)
            vec = v if vec is None else vec + v
        sims = self._scores_from_vector(vec)
        liked_set = set(indices)
        order = np.argsort(-sims)
        order = np.array([i for i in order if i not in liked_set])
        top_idx = order[:n]
        out = self.df.loc[top_idx, ["title","type","listed_in","release_year","description"]].copy()
        out["score"] = sims[top_idx]
        return out.reset_index(drop=True)

    def search(self, query: str, k: int = 15) -> pd.DataFrame:
        q = query.strip().lower()
        mask = self.df["title_clean"].str.lower().str.contains(re.escape(q), na=False)
        out = self.df.loc[mask, ["title","type","listed_in","release_year"]].head(k).copy()
        return out.reset_index(drop=True)

if __name__ == "__main__":
    pd.set_option("display.max_colwidth", 120)
    data_path = Path(CSV_PATH)
    if not data_path.exists():
        raise SystemExit(f"CSV not found at {data_path.resolve()}.\nDownload Kaggle 'netflix_titles.csv' and update CSV_PATH.")
    print("Loading data...")
    df = read_data(CSV_PATH)
    print(f"Loaded {len(df):,} titles.")
    print("Building recommender (TF-IDF → cosine similarity)...")
    rec = NetflixRecommender(df)
    print("Ready!\n")
    sample_title = "Breaking Bad"
    try:
        print(f"Top recommendations similar to: {sample_title}")
        print(rec.recommend_by_title(sample_title, n=10))
    except KeyError as e:
        print(e)
    likes = ["Narcos", ("Money Heist", 2.0)]
    try:
        print("\nPersonalized mix based on likes:", likes)
        print(rec.recommend_for_user(likes, n=10))
    except KeyError as e:
        print(e)
    print("\nSearch results for 'dark':")
    print(rec.search("dark"))

df = pd.read_csv(CSV_PATH)
genres = df["listed_in"].dropna().str.split(", ")
genres = genres.explode()
genre_counts = genres.value_counts().head(15)
plt.figure(figsize=(10,6))
sns.barplot(x=genre_counts.values, y=genre_counts.index)
plt.title("Top 15 Netflix Genres Distribution")
plt.xlabel("Number of Titles")
plt.ylabel("Genre")
plt.tight_layout()
plt.show()
df = df.dropna(subset=["rating", "release_year"])
df["rating_code"] = df["rating"].astype("category").cat.codes
corr = df[["release_year","rating_code"]].corr()
plt.figure(figsize=(5,4))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation between Release Year and Rating Code")
plt.show()
plt.figure(figsize=(12,6))
sns.countplot(x="release_year", data=df, order=sorted(df["release_year"].unique()))
plt.xticks(rotation=90)
plt.title("Number of Titles Released per Year")
plt.xlabel("Release Year")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
df = pd.read_csv("netflix_titles.csv")
df = df.fillna("")
df["soup"] = df["title"] + " " + df["listed_in"] + " " + df["description"]
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["soup"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()
def recommend(title, n=10):
    if title not in indices:
        return f"'{title}' not found in dataset!"
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df.iloc[movie_indices][["title", "listed_in", "release_year"]]
print("Recommendations for Breaking Bad:")
print(recommend("Breaking Bad", n=5))
