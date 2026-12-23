"""Reproducible experiments. Two commands, so that tuning cannot touch the test set by accident.

    python -m src.experiments tune    validation only: grids, fusion, cold start -> frozen config
    python -m src.experiments final   reads the frozen config, scores the test set once

Everything is written to results/experiments/.
"""

import argparse
import hashlib
import itertools
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.collaborative import interaction_matrix
from src.data import (
    CONFIG,
    PROJECT_ROOT,
    global_time_split,
    load_movies,
    load_ratings,
    load_tags,
    time_split,
    training_tags,
)
from src.evaluate import (
    beyond_accuracy_metrics,
    bootstrap_mean_ci,
    build_seen_mask,
    genre_vectors,
    holm_adjust,
    paired_permutation_pvalue,
    per_user_metrics,
    relevant_movies_per_user,
)
from src.models import (
    COLLABORATIVE,
    TrainingData,
    fit_model,
    fuse,
    profiles_from_picks,
    profiles_from_ratings,
    score_model,
)
from src.recommenders import hybrid_scores, normalize_per_user, top_k_recommendations

logger = logging.getLogger(__name__)

SETTINGS = CONFIG["experiments"]
METRIC = SETTINGS["selection_metric"]
K = CONFIG["top_k"]
OUT_DIR = PROJECT_ROOT / CONFIG["paths"]["results_dir"] / "experiments"
FROZEN_CONFIG = OUT_DIR / "selected_config.json"
PUBLISHED_SVD = {"n_components": 50}  # tuned in notebooks/02_results.ipynb, kept as is
# family -> how many processes share its grid
TUNED_FAMILIES = {"content": 1, "pure_svd": 1, "item_knn": 4, "ease": 1, "als": 6}
N_WORKERS = min(8, os.cpu_count() or 1)
THREADS_PER_WORKER = 2


@dataclass(frozen=True)
class EvaluationData:
    training: TrainingData
    seen: pd.DataFrame  # never recommended
    held_out: pd.DataFrame  # what we try to predict

    @property
    def axes(self):
        return self.training.movie_ids, self.training.user_ids


def _training_data(train, held_out, movies, tags) -> TrainingData:
    return TrainingData(
        train=train,
        movies=movies,
        tags=training_tags(tags, train, held_out),
        movie_ids=sorted(train.movieId.unique()),
        user_ids=sorted(train.userId.unique()),
    )


def load_validation_data() -> EvaluationData:
    """Train + validation. The test rows are dropped here and never returned."""
    train, val, test = time_split(load_ratings())
    held_out = pd.concat([val, test])
    training = _training_data(train, held_out, load_movies(), load_tags())
    return EvaluationData(training, seen=train, held_out=val)


def load_test_data() -> EvaluationData:
    """Same models (fitted on train only); validation movies now count as seen."""
    train, val, test = time_split(load_ratings())
    held_out = pd.concat([val, test])
    training = _training_data(train, held_out, load_movies(), load_tags())
    return EvaluationData(training, seen=pd.concat([train, val]), held_out=test)


LOADERS = {"validation": load_validation_data, "test": load_test_data}


# --- shared evaluation ---------------------------------------------------------------------------------


def summarize(recommendations: dict, data: EvaluationData, genres):
    movie_ids, user_ids = data.axes
    relevant = relevant_movies_per_user(data.held_out, user_ids)
    per_user = per_user_metrics(recommendations, relevant, K)
    lists = beyond_accuracy_metrics(
        recommendations, movie_ids, data.training.train, genres
    )
    return {**per_user.mean().to_dict(), **lists}, per_user


def evaluate_scores(scores, data: EvaluationData, seen_mask, genres):
    recommendations = top_k_recommendations(scores, *data.axes, seen_mask, K)
    return *summarize(recommendations, data, genres), recommendations


def _setup(data: EvaluationData):
    movie_ids, user_ids = data.axes
    return (
        profiles_from_ratings(data.training.train, movie_ids, user_ids),
        build_seen_mask(data.seen, movie_ids, user_ids),
        genre_vectors(data.training.movies, movie_ids),
    )


def _scores(family, params, data, profiles):
    return score_model(
        family, params, fit_model(family, params, data.training), profiles
    )


def _best(table: pd.DataFrame) -> dict:
    """Highest validation score; on an exact tie the earlier, simpler grid point wins."""
    return json.loads(table.loc[table[METRIC].idxmax(), "params"])


def _grid(settings: dict) -> list[dict]:
    return [
        dict(zip(settings, values)) for values in itertools.product(*settings.values())
    ]


# --- tuning (validation only) --------------------------------------------------------------------------


def tune_points(family: str, points: list[tuple[int, dict]]) -> pd.DataFrame:
    """Score some grid points of one model family. Runs in its own process."""
    with threadpool_limits(THREADS_PER_WORKER):
        data = load_validation_data()
        profiles, seen_mask, genres = _setup(data)
        rows = []
        for position, params in points:
            started = time.perf_counter()
            scores = _scores(family, params, data, profiles)
            seconds = time.perf_counter() - started
            summary, _, _ = evaluate_scores(scores, data, seen_mask, genres)
            rows.append(
                {
                    "family": family,
                    "grid_position": position,
                    "params": json.dumps(params),
                    **summary,
                    "fit_and_score_seconds": round(seconds, 2),
                }
            )
    return pd.DataFrame(rows)


def tune_all_families(pool) -> dict[str, pd.DataFrame]:
    """The slow grids are dealt out to several processes so that one family does not hold up the rest."""
    futures = {family: [] for family in TUNED_FAMILIES}
    for family, n_parts in TUNED_FAMILIES.items():
        points = list(enumerate(_grid(SETTINGS[family])))
        for part in range(n_parts):
            job = pool.submit(tune_points, family, points[part::n_parts])
            futures[family].append(job)
    return {
        family: pd.concat([job.result() for job in jobs])
        .sort_values("grid_position")
        .reset_index(drop=True)
        for family, jobs in futures.items()
    }


def fusion_grid(main: str) -> list[dict]:
    settings = SETTINGS["fusion"]
    pair = [main, "content"]
    grid = [
        {"method": "weighted", "members": pair, "side_weight": w}
        for w in settings["content_weight"]
    ]
    grid += [
        {"method": "adaptive", "members": pair, "c": c} for c in settings["adaptive_c"]
    ]
    grid += [
        {"method": "rerank", "members": pair, "n_candidates": n, "side_weight": w}
        for n in settings["rerank_candidates"]
        for w in settings["content_weight"]
    ]
    member_sets = (
        pair,
        [main, "content", "popularity"],
        list(COLLABORATIVE),
        [*COLLABORATIVE, "content"],
    )
    grid += [
        {"method": "rrf", "members": members, "rrf_k": k}
        for members in member_sets
        for k in settings["rrf_k"]
    ]
    return grid


def diagnose_alpha(all_scores: dict, data, seen_mask, genres) -> pd.DataFrame:
    """Why did the published hybrid pick alpha = 1.0? Same min-max blend, finer grid near 1, plus the
    spread of each normalised score: the narrower one loses its say whatever alpha is."""
    svd, content = all_scores["svd"], all_scores["content_v1"]
    spreads = {
        "svd_spread": float(normalize_per_user(svd).std(axis=1).mean()),
        "content_spread": float(normalize_per_user(content).std(axis=1).mean()),
    }
    rows = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 1.0):
        blended = hybrid_scores(svd, content, alpha)
        summary, _, _ = evaluate_scores(blended, data, seen_mask, genres)
        rows.append({"alpha": alpha, **summary, **spreads})
    return pd.DataFrame(rows)


def cold_start_fold(split: str, configs: dict, fold: int) -> dict:
    """Recommendations for the users of one fold, from models that never saw those users.

    Each held-out user is reduced to their n most recent train likes, which is all the model gets.
    Everything they rated before the evaluation window stays excluded, as in the main evaluation.
    """
    with threadpool_limits(THREADS_PER_WORKER):
        data = LOADERS[split]()
        movie_ids, user_ids = data.axes
        n_folds = SETTINGS["cold_start_folds"]
        shuffled = np.random.default_rng(CONFIG["seed"]).permutation(len(user_ids))
        cold_users = [user_ids[i] for i in np.flatnonzero(shuffled % n_folds == fold)]
        seen_mask = build_seen_mask(data.seen, movie_ids, cold_users)

        train = data.training.train
        is_cold = train.userId.isin(cold_users)
        known = replace(data.training, train=train[~is_cold])
        fitted = {
            name: fit_model(name, params, known)
            for name, params in configs["models"].items()
        }
        likes = train[is_cold & (train.rating >= CONFIG["relevant_threshold"])]
        likes = likes.sort_values(["userId", "timestamp", "movieId"])

        recommendations = {}
        for n in SETTINGS["cold_start_profile_sizes"]:
            picks = likes.groupby("userId").tail(n)
            liked = interaction_matrix(picks, movie_ids, cold_users)
            profiles = profiles_from_picks(liked, known.train.rating.mean())
            scores = {
                name: score_model(name, params, fitted[name], profiles)
                for name, params in configs["models"].items()
            }
            scores["hybrid"] = fuse(configs["hybrid"], scores, profiles, seen_mask)
            for name, matrix in scores.items():
                recommendations[name, n] = top_k_recommendations(
                    matrix, movie_ids, cold_users, seen_mask, K
                )
    return recommendations


def cold_start_table(pool, split: str, configs: dict):
    """Accuracy for people the model has never seen, who only name a few movies they like."""
    jobs = [
        pool.submit(cold_start_fold, split, configs, fold)
        for fold in range(SETTINGS["cold_start_folds"])
    ]
    merged = {}
    for job in jobs:
        for key, recommendations in job.result().items():
            merged.setdefault(key, {}).update(recommendations)

    data = LOADERS[split]()
    genres = genre_vectors(data.training.movies, data.training.movie_ids)
    rows, per_user = [], {}
    for (name, n), recommendations in merged.items():
        summary, per_user[name, n] = summarize(recommendations, data, genres)
        low, high = bootstrap_mean_ci(
            per_user[name, n][METRIC], SETTINGS["bootstrap_samples"]
        )
        interval = {f"{METRIC}_low": low, f"{METRIC}_high": high}
        rows.append({"model": name, "n_picks": n, **summary, **interval})
    return pd.DataFrame(rows), per_user


def choose(
    incumbent: str, challenger: str, challenger_values, incumbent_values
) -> dict:
    """Keep the incumbent unless the challenger's paired gain is clearly above zero. The challenger is the
    best of many candidates, so a tiny lead is what luck alone would produce."""
    difference = challenger_values - incumbent_values
    low, high = bootstrap_mean_ci(difference, SETTINGS["bootstrap_samples"])
    return {
        "selected": challenger if low > 0 else incumbent,
        "incumbent": incumbent,
        "challenger": challenger,
        "gain": round(float(difference.mean()), 6),
        "gain_ci": [round(low, 6), round(high, 6)],
    }


def tune() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        tables = tune_all_families(pool)
        pd.concat(tables.values()).to_csv(OUT_DIR / "validation_grid.csv", index=False)

        models = {
            "popularity": {},
            "content_v1": {},
            "svd": PUBLISHED_SVD,
            **{family: _best(table) for family, table in tables.items()},
        }
        data = load_validation_data()
        profiles, seen_mask, genres = _setup(data)
        scores = {
            name: _scores(name, params, data, profiles)
            for name, params in models.items()
        }
        warm, per_user = {}, {}
        for name, matrix in scores.items():
            warm[name], per_user[name], _ = evaluate_scores(
                matrix, data, seen_mask, genres
            )
        best_single = max(COLLABORATIVE, key=lambda name: warm[name][METRIC])

        rows, blends = [], []
        for params in fusion_grid(best_single):
            fused = fuse(params, scores, profiles, seen_mask)
            summary, users, _ = evaluate_scores(fused, data, seen_mask, genres)
            blends.append(users[METRIC])
            rows.append(
                {"method": params["method"], "params": json.dumps(params), **summary}
            )
        fusion_table = pd.DataFrame(rows)
        fusion_table.to_csv(OUT_DIR / "validation_fusion.csv", index=False)
        best_blend = int(fusion_table[METRIC].idxmax())
        warm["hybrid"] = rows[best_blend]

        configs = {"models": models, "hybrid": _best(fusion_table)}
        cold, cold_users = cold_start_table(pool, "validation", configs)

    cold.to_csv(OUT_DIR / "validation_cold_start.csv", index=False)
    diagnose_alpha(scores, data, seen_mask, genres).to_csv(
        OUT_DIR / "validation_alpha_diagnosis.csv", index=False
    )
    warm_table = pd.DataFrame(warm).T.drop(columns=["method", "params"])
    warm_table.rename_axis("model").to_csv(OUT_DIR / "validation_models.csv")

    sizes = SETTINGS["cold_start_profile_sizes"]
    cold_mean = {
        name: sum(cold_users[name, n][METRIC] for n in sizes) / len(sizes)
        for name in [*models, "hybrid"]
    }
    warm_choice = choose(
        best_single, "hybrid", blends[best_blend], per_user[best_single][METRIC]
    )
    # Everyone who uses the app is a new user, so the last word goes to the cold-start experiment.
    incumbent = warm_choice["selected"]
    rivals = [name for name in (*COLLABORATIVE, "hybrid") if name != incumbent]
    best_rival = max(rivals, key=lambda name: cold_mean[name].mean())
    cold_choice = choose(
        incumbent, best_rival, cold_mean[best_rival], cold_mean[incumbent]
    )
    configs["selection"] = {
        "metric": METRIC,
        "split": "validation",
        "warm_users": warm_choice,
        "new_users": cold_choice,
        "deployed": cold_choice["selected"],
    }
    FROZEN_CONFIG.write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
    logger.info("selection: %s", configs["selection"])


# --- final evaluation (test) ---------------------------------------------------------------------------


def compare_to(baseline: str, per_user: dict, metric: str) -> pd.DataFrame:
    """Paired comparison of every other model with one baseline, on the same users."""
    n_samples = SETTINGS["bootstrap_samples"]
    rows = []
    for name, table in per_user.items():
        if name == baseline:
            continue
        difference = table[metric] - per_user[baseline][metric]
        low, high = bootstrap_mean_ci(difference, n_samples)
        rows.append(
            {
                "baseline": baseline,
                "model": name,
                "metric": metric,
                "difference": difference.mean(),
                "ci_low": low,
                "ci_high": high,
                "p_value": paired_permutation_pvalue(difference, n_samples),
            }
        )
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result.p_value)
    return result


def activity_segments(per_user: dict, train: pd.DataFrame) -> pd.DataFrame:
    """Accuracy for light, medium and heavy raters (terciles of train ratings)."""
    n_ratings = train.groupby("userId").size()
    segments = pd.qcut(n_ratings, 3, labels=["light", "medium", "heavy"])
    rows = []
    for name, table in per_user.items():
        grouped = table[METRIC].groupby(segments.reindex(table.index), observed=True)
        for segment, values in grouped:
            low, high = bootstrap_mean_ci(values, 2000)
            rows.append(
                {
                    "model": name,
                    "segment": segment,
                    "n_users": len(values),
                    METRIC: values.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def popularity_segments(recommendations: dict, data: EvaluationData) -> pd.DataFrame:
    """Of the relevant held-out movies in each popularity band, how many did the model find?"""
    counts = data.training.train.movieId.value_counts()
    relevant = data.held_out[data.held_out.rating >= CONFIG["relevant_threshold"]]
    n_ratings = relevant.movieId.map(counts).fillna(0)
    bands = pd.cut(
        n_ratings, [-1, 0, 9, 49, np.inf], labels=["0", "1-9", "10-49", "50+"]
    )
    rows = []
    for name, recs in recommendations.items():
        found = pd.Series(
            [m in recs[u] for u, m in zip(relevant.userId, relevant.movieId)],
            index=relevant.index,
        )
        for band, values in found.groupby(bands, observed=False):
            rows.append(
                {
                    "model": name,
                    "train_ratings": band,
                    "n_relevant": len(values),
                    "found": int(values.sum()),
                    "recall": values.mean(),
                }
            )
    return pd.DataFrame(rows)


def global_split_check(configs: dict) -> pd.DataFrame:
    """Robustness: one calendar cut-off for everybody, so no train rating is newer than any held-out one.

    Hyperparameters stay frozen. Only people with history on both sides of the cut-off can be scored.
    """
    train, later = global_time_split(load_ratings(), SETTINGS["global_train_share"])
    training = _training_data(train, later, load_movies(), load_tags())
    later = later[later.movieId.isin(training.movie_ids)]
    data = EvaluationData(training, seen=train, held_out=later)
    results, per_user = run_configs(configs, data)[:2]
    results["n_users"] = len(per_user["popularity"])
    return results


def run_configs(configs: dict, data: EvaluationData):
    profiles, seen_mask, genres = _setup(data)
    scores = {
        name: _scores(name, params, data, profiles)
        for name, params in configs["models"].items()
    }
    scores["hybrid"] = fuse(configs["hybrid"], scores, profiles, seen_mask)
    rows, per_user, recommendations = [], {}, {}
    for name, matrix in scores.items():
        summary, per_user[name], recommendations[name] = evaluate_scores(
            matrix, data, seen_mask, genres
        )
        low, high = bootstrap_mean_ci(
            per_user[name][METRIC], SETTINGS["bootstrap_samples"]
        )
        rows.append(
            {"model": name, **summary, f"{METRIC}_low": low, f"{METRIC}_high": high}
        )
    return pd.DataFrame(rows), per_user, recommendations


def config_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def final(allow_new_config: bool = False) -> None:
    """Score the frozen configuration on the test set.

    Repeating the same configuration is reproduction and always allowed. Testing a *different* one after
    seeing test results is how test sets get overfitted, so that needs an explicit flag.
    """
    if not FROZEN_CONFIG.exists():
        raise SystemExit("No frozen config. Run: python -m src.experiments tune")
    text = FROZEN_CONFIG.read_text(encoding="utf-8")
    configs, fingerprint = json.loads(text), config_fingerprint(text)
    record = OUT_DIR / "test_run.json"
    if record.exists() and not allow_new_config:
        previous = json.loads(record.read_text(encoding="utf-8"))["config_fingerprint"]
        if previous != fingerprint:
            raise SystemExit(
                f"The test set was already used with config {previous}; this one is {fingerprint}. "
                "Re-testing after changing the config invalidates the result. "
                "If that is really intended, pass --allow-new-config and report it."
            )

    data = load_test_data()
    results, per_user, recommendations = run_configs(configs, data)
    results.to_csv(OUT_DIR / "test_models.csv", index=False)
    comparisons = [
        compare_to(baseline, per_user, metric)
        for baseline in ("popularity", "svd", configs["selection"]["deployed"])
        for metric in (METRIC, "precision_at_k")
    ]
    pd.concat(comparisons).to_csv(OUT_DIR / "test_comparisons.csv", index=False)
    activity_segments(per_user, data.training.train).to_csv(
        OUT_DIR / "test_by_activity.csv", index=False
    )
    popularity_segments(recommendations, data).to_csv(
        OUT_DIR / "test_by_movie_popularity.csv", index=False
    )
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        cold, _ = cold_start_table(pool, "test", configs)
    cold.to_csv(OUT_DIR / "test_cold_start.csv", index=False)
    global_split_check(configs).to_csv(OUT_DIR / "global_split_check.csv", index=False)
    record.write_text(
        json.dumps(
            {
                "config_fingerprint": fingerprint,
                "n_users_evaluated": len(per_user["popularity"]),
                "n_users_skipped": len(data.training.user_ids)
                - len(per_user["popularity"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tune")
    final_parser = commands.add_parser("final")
    final_parser.add_argument("--allow-new-config", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = time.perf_counter()
    if args.command == "tune":
        tune()
    else:
        final(args.allow_new_config)
    logger.info("done in %.0f s, results in %s", time.perf_counter() - started, OUT_DIR)


if __name__ == "__main__":
    main()
