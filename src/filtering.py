"""Model-specific interaction filtering; master inputs are never mutated."""
import pandas as pd


def converge_min_activity(ratings: pd.DataFrame, min_user_ratings: int = 20,
                          min_movie_ratings: int = 20) -> pd.DataFrame:
    """Iteratively retain users and movies meeting activity thresholds."""
    if min_user_ratings < 1 or min_movie_ratings < 1:
        raise ValueError("Minimum activity thresholds must be positive")
    result = ratings.copy()
    while True:
        before = len(result)
        users = result.UserID.value_counts()
        result = result[result.UserID.isin(users[users >= min_user_ratings].index)]
        movies = result.MovieID.value_counts()
        result = result[result.MovieID.isin(movies[movies >= min_movie_ratings].index)]
        if len(result) == before:
            return result.copy()


def positive_baskets(ratings: pd.DataFrame, threshold: float = 4.0) -> pd.DataFrame:
    """Build a boolean user by movie basket matrix from positive ratings."""
    liked = ratings.loc[ratings.Rating >= threshold, ["UserID", "MovieID"]]
    return pd.crosstab(liked.UserID, liked.MovieID).gt(0)
