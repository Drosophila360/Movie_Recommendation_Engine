"""Content based item feature and similarity interfaces."""
import pandas as pd


def genre_features(movies: pd.DataFrame) -> pd.DataFrame:
    """Return genre one-hot features indexed by MovieID, including all items."""
    tokens = movies.Genres.fillna("").str.split("|")
    genres = sorted({g.strip() for row in tokens for g in row if g.strip() and g != "(no genres listed)"})
    return pd.DataFrame({g: tokens.map(lambda xs: int(g in [x.strip() for x in xs]))
                         for g in genres}, index=pd.Index(movies.MovieID, name="MovieID"))


def tfidf_metadata(movies: pd.DataFrame, *, text_columns=("Title", "Genres")):
    """Build sparse TF-IDF metadata features without dropping cold-start items."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    text = movies[list(text_columns)].fillna("").astype(str).agg(" ".join, axis=1)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(text)
    return matrix, vectorizer, movies.MovieID.to_numpy()


def item_similarity(feature_matrix, *, metric="cosine"):
    """Create the item similarity interface; row order follows input item IDs."""
    from sklearn.metrics.pairwise import cosine_similarity
    if metric != "cosine":
        raise ValueError("Only cosine similarity is currently supported")
    return cosine_similarity(feature_matrix, dense_output=False)
