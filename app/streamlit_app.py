"""Pick a few movies you like, get 10 hybrid recommendations with a one-line reason each."""

import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import CONFIG, load_movies, load_ratings, load_tags, time_split
from src.recommenders import (
    build_movie_text,
    content_scores_for_picks,
    fit_content_vectors,
    fit_svd,
    hybrid_scores,
    most_similar_liked_movie,
    project_new_user_svd,
)

BEST_N_COMPONENTS = 50  # from notebooks/02_results.ipynb tuning on validation
BEST_ALPHA = 1.0  # from notebooks/02_results.ipynb tuning on validation


@st.cache_resource
def load_models():
    ratings = load_ratings()
    movies = load_movies()
    tags = load_tags()
    train, _val, _test = time_split(ratings)
    movie_ids = sorted(train.movieId.unique())
    user_ids = sorted(train.userId.unique())

    movie_text = build_movie_text(movies, tags)
    _vectorizer, movie_vectors = fit_content_vectors(movie_text, movie_ids)
    svd, _user_factors, _user_means = fit_svd(
        train, movie_ids, user_ids, n_components=BEST_N_COMPONENTS
    )
    global_mean = train.rating.mean()

    return movies, movie_ids, movie_vectors, svd, global_mean


movies, movie_ids, movie_vectors, svd, global_mean = load_models()
titles = movies.set_index("movieId")["title"]
selectable_titles = titles.reindex(movie_ids)  # only movies the models were fit on

st.title("Movie Mind")
st.write("Pick 3 to 10 movies you like, get 10 recommendations with a reason for each.")

choices = st.multiselect(
    "Movies you like", options=selectable_titles, max_selections=10
)
picked_ids = selectable_titles[selectable_titles.isin(choices)].index.tolist()

if len(picked_ids) < 3:
    st.info("Pick at least 3 movies.")
else:
    content_row = content_scores_for_picks(movie_vectors, movie_ids, picked_ids)
    svd_row = project_new_user_svd(svd, global_mean, movie_ids, picked_ids)
    hybrid_row = hybrid_scores(
        svd_row.reshape(1, -1), content_row.reshape(1, -1), alpha=BEST_ALPHA
    )[0]

    movie_ids_arr = np.array(movie_ids)
    already_picked = np.isin(movie_ids_arr, picked_ids)
    masked = np.where(already_picked, -np.inf, hybrid_row)
    top_movie_ids = movie_ids_arr[np.argsort(-masked)[: CONFIG["top_k"]]]

    st.subheader("Recommendations")
    for movie_id in top_movie_ids:
        reason_id = most_similar_liked_movie(
            movie_id, picked_ids, movie_vectors, movie_ids
        )
        reason = (
            f"Because you liked {titles[reason_id]}"
            if reason_id is not None
            else "Based on your picks"
        )
        st.markdown(f"**{titles[movie_id]}** - {reason}")
