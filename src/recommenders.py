"""Popularity, content-based, SVD and hybrid recommenders.

Every *_scores function returns a dense (n_users, n_movies) array aligned to the
given movie_ids / user_ids ordering, so they can be combined, masked and ranked
the same way regardless of how each one computes its numbers.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.data import CONFIG

RELEVANT_THRESHOLD = CONFIG["relevant_threshold"]


def popularity_scores(
    train: pd.DataFrame,
    movie_ids,
    min_ratings: int = CONFIG["popularity"]["min_ratings"],
):
    """Score = count of ratings >= RELEVANT_THRESHOLD, zeroed out below min_ratings. Same for every user."""
    liked_counts = train[train.rating >= RELEVANT_THRESHOLD].groupby("movieId").size()
    liked_counts = liked_counts[liked_counts >= min_ratings]
    scores = pd.Series(0.0, index=movie_ids)
    scores.loc[scores.index.intersection(liked_counts.index)] = liked_counts
    return scores.values


def build_movie_text(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.Series:
    """genres + that movie's tags, lowercased, as one string per movieId."""
    tag_text = (
        tags.groupby("movieId")["tag"]
        .apply(lambda s: " ".join(s.astype(str)))
        .rename("tag_text")
    )
    merged = movies.set_index("movieId").join(tag_text, how="left")
    genres_text = (
        merged["genres"]
        .replace("(no genres listed)", "")
        .str.replace("|", " ", regex=False)
    )
    text = (genres_text + " " + merged["tag_text"].fillna("")).str.lower()
    return text


def fit_content_vectors(movie_text: pd.Series, movie_ids):
    """TF-IDF vectorizer fit on the given movies, rows ordered to match movie_ids."""
    text_ordered = movie_text.reindex(movie_ids).fillna("")
    vectorizer = TfidfVectorizer()
    movie_vectors = vectorizer.fit_transform(text_ordered)
    return vectorizer, movie_vectors


def fit_structured_content_vectors(
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    movie_ids,
    tag_weight: float = 1.0,
    decade_weight: float = 0.0,
):
    """One TF-IDF block per kind of feature, each L2-normalised, then weighted and joined.

    Differences from fit_content_vectors, which treats everything as one bag of words:
    - a genre is one token ("Sci-Fi" is not split into "sci" and "fi");
    - a tag is one phrase ("dark comedy" does not match the genre Comedy);
    - a heavily tagged movie does not drown out its own genres, because the blocks are normalised apart.
    """
    catalogue = movies.set_index("movieId").reindex(movie_ids)
    genres = catalogue["genres"].replace("(no genres listed)", "").fillna("")
    tag_phrases = (
        tags.assign(tag=tags.tag.astype(str).str.lower().str.strip())
        .drop_duplicates(["movieId", "tag"])
        .groupby("movieId")["tag"]
        .agg("|".join)
        .reindex(movie_ids)
        .fillna("")
    )
    years = catalogue["title"].str.extract(r"\((\d{4})\)\s*$", expand=False)
    decades = years.str[:3].fillna("")

    blocks = []
    for text, weight in (
        (genres, 1.0),
        (tag_phrases, tag_weight),
        (decades, decade_weight),
    ):
        if weight > 0 and (text != "").any():
            vectorizer = TfidfVectorizer(tokenizer=_split_pipes, token_pattern=None)
            blocks.append(weight * vectorizer.fit_transform(text))
    return normalize(sparse.hstack(blocks, format="csr"))


def _split_pipes(text: str) -> list[str]:
    return [token for token in text.split("|") if token]


def centered_profile_scores(train: pd.DataFrame, movie_vectors, movie_ids, user_ids):
    """Like content_scores, but every rating counts: above the user's own mean pulls the profile towards a
    movie, below it pushes away."""
    ratings = centered_ratings(train, movie_ids, user_ids)
    return cosine_similarity(ratings @ movie_vectors, movie_vectors)


def centered_ratings(train: pd.DataFrame, movie_ids, user_ids) -> sparse.csr_matrix:
    """Sparse user x movie matrix of (rating - that user's mean)."""
    movie_pos = pd.Series(range(len(movie_ids)), index=movie_ids)
    user_pos = pd.Series(range(len(user_ids)), index=user_ids)
    train = train[
        train.movieId.isin(movie_pos.index) & train.userId.isin(user_pos.index)
    ]
    centered = train.rating - train.groupby("userId").rating.transform("mean")
    positions = (user_pos.loc[train.userId].values, movie_pos.loc[train.movieId].values)
    return sparse.csr_matrix(
        (centered.values, positions), shape=(len(user_ids), len(movie_ids))
    )


def content_scores(train: pd.DataFrame, movie_vectors, movie_ids, user_ids):
    """Cosine similarity between each user's profile (mean TF-IDF of movies they liked) and every movie."""
    movie_pos = pd.Series(range(len(movie_ids)), index=movie_ids)
    user_pos = pd.Series(range(len(user_ids)), index=user_ids)
    liked = train[
        (train.rating >= RELEVANT_THRESHOLD)
        & train.movieId.isin(movie_pos.index)
        & train.userId.isin(user_pos.index)
    ]

    rows = user_pos.loc[liked.userId].values
    cols = movie_pos.loc[liked.movieId].values
    liked_matrix = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(user_ids), len(movie_ids))
    )

    counts = np.asarray(liked_matrix.sum(axis=1)).ravel()
    counts[counts == 0] = (
        1  # users with no liked movie in train get an all-zero profile
    )
    profiles = (liked_matrix @ movie_vectors).toarray() / counts[:, None]
    return cosine_similarity(profiles, movie_vectors)


def content_scores_for_picks(movie_vectors, movie_ids, picked_movie_ids):
    """Cosine similarity between every movie and the mean TF-IDF vector of a one-off list of picked movies."""
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    picked_idx = [movie_pos[m] for m in picked_movie_ids if m in movie_pos]
    profile = np.asarray(movie_vectors[picked_idx].mean(axis=0))
    return cosine_similarity(profile, movie_vectors).ravel()


def fit_svd(
    train: pd.DataFrame,
    movie_ids,
    user_ids,
    n_components: int,
    seed: int = CONFIG["seed"],
):
    """Fit TruncatedSVD on the user-mean-centred train matrix. Returns (svd, user_factors, user_means)."""
    movie_pos = pd.Series(range(len(movie_ids)), index=movie_ids)
    user_pos = pd.Series(range(len(user_ids)), index=user_ids)
    train = train[
        train.movieId.isin(movie_pos.index) & train.userId.isin(user_pos.index)
    ]

    user_means = train.groupby("userId").rating.mean().reindex(user_ids).fillna(0.0)
    centered = train.rating.values - user_means.loc[train.userId].values
    rows = user_pos.loc[train.userId].values
    cols = movie_pos.loc[train.movieId].values
    matrix = sparse.csr_matrix(
        (centered, (rows, cols)), shape=(len(user_ids), len(movie_ids))
    )

    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    user_factors = svd.fit_transform(matrix)
    return svd, user_factors, user_means


def svd_scores_from_fit(svd, user_factors, user_means):
    reconstruction = user_factors @ svd.components_
    return reconstruction + user_means.values[:, None]


def svd_scores(
    train: pd.DataFrame,
    movie_ids,
    user_ids,
    n_components: int,
    seed: int = CONFIG["seed"],
):
    """Reconstruct the user-mean-centred train matrix with TruncatedSVD, add the mean back."""
    svd, user_factors, user_means = fit_svd(
        train, movie_ids, user_ids, n_components, seed
    )
    return svd_scores_from_fit(svd, user_factors, user_means)


def project_new_user_svd(
    svd, global_mean: float, movie_ids, picked_movie_ids, liked_rating: float = 5.0
):
    """Fold a user who isn't in train into a fitted SVD: picked movies get liked_rating - global_mean,
    everything else 0 (same convention as an existing user's centred, mostly-unobserved row), then project
    through the trained components and add global_mean back."""
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    picked_idx = [movie_pos[m] for m in picked_movie_ids if m in movie_pos]
    vector = np.zeros((1, len(movie_ids)))
    vector[0, picked_idx] = liked_rating - global_mean
    user_factors = svd.transform(vector)
    reconstruction = user_factors @ svd.components_
    return (reconstruction + global_mean).ravel()


def normalize_per_user(scores):
    """Min-max normalize each row to [0, 1]; a row with no spread becomes all zeros."""
    row_min = scores.min(axis=1, keepdims=True)
    row_max = scores.max(axis=1, keepdims=True)
    row_range = row_max - row_min
    row_range[row_range == 0] = 1
    return (scores - row_min) / row_range


def hybrid_scores(svd_score_matrix, content_score_matrix, alpha: float):
    return alpha * normalize_per_user(svd_score_matrix) + (
        1 - alpha
    ) * normalize_per_user(content_score_matrix)


def top_k_recommendations(
    scores,
    movie_ids,
    user_ids,
    seen_mask,
    k: int = CONFIG["top_k"],
    tie_seed: int = CONFIG["seed"],
):
    """seen_mask: boolean array same shape as scores, True where that user/movie pair must be excluded.

    Ties are broken by a fixed random movie order. Breaking them by movieId would look harmless but is not:
    low ids are the oldest, most-rated movies in MovieLens, so it would quietly add a popularity signal to
    any model that produces many ties (content-based does). A user with fewer than k unseen movies gets a
    shorter list, never a seen movie as padding.
    """
    masked = np.where(seen_mask, -np.inf, np.round(scores, 10))
    order = np.random.default_rng(tie_seed).permutation(masked.shape[1])
    shuffled = -masked[:, order]
    shuffled_ids = np.asarray(movie_ids)[order]
    k = min(k, shuffled.shape[1])
    thresholds = np.partition(shuffled, k - 1, axis=1)[:, k - 1]

    recommendations = {}
    for i, user_id in enumerate(user_ids):
        candidates = np.flatnonzero(shuffled[i] <= thresholds[i])
        candidates = candidates[np.isfinite(shuffled[i, candidates])]
        best_first = candidates[np.argsort(shuffled[i, candidates], kind="stable")]
        recommendations[user_id] = shuffled_ids[best_first[:k]].tolist()
    return recommendations


def most_similar_liked_movie(movie_id, liked_movie_ids: list, movie_vectors, movie_ids):
    """For the app's "because you liked X": the liked movie most similar to movie_id by content cosine."""
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    candidates = [m for m in liked_movie_ids if m in movie_pos and m != movie_id]
    if not candidates:
        return None
    target_vec = movie_vectors[movie_pos[movie_id]]
    candidate_idx = [movie_pos[m] for m in candidates]
    sims = cosine_similarity(target_vec, movie_vectors[candidate_idx]).ravel()
    return candidates[int(np.argmax(sims))]
