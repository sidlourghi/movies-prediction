# Movie Mind

A movie recommender on MovieLens, with an evaluation I can defend and an app anyone can use.

It compares nine recommenders on held-out ratings, with confidence intervals and significance tests, and runs the
one chosen on validation data in a Streamlit app in six languages. Side project for AI and Data
Science master's applications.

![Home page: the next film to watch, and how much each liked film counted](docs/screenshots/home.png)

**Main result.** EASE, a linear item-to-item model, reaches NDCG@10 = 0.061 on the test set against 0.041 for
recommending the most popular movies: 49% higher, 95% interval of the difference [0.008, 0.033], p = 0.009 after
correction for multiple tests.

**A correction.** The first version of this project said its SVD beat popularity by "a real but small
improvement" (Precision@10 0.0190 against 0.0177). Tested properly, that difference is not distinguishable from
zero: +0.0013, 95% interval [−0.0031, 0.0059], p = 0.63. The same holds for NDCG@10 (p = 0.76).

## Contents

[Features](#features) ·
[Architecture](#architecture) ·
[Install and run](#install-and-run) ·
[Dataset](#dataset) ·
[Models](#models) ·
[Evaluation](#evaluation) ·
[Results](#results) ·
[What did not work](#what-did-not-work) ·
[Countries, currencies, languages](#countries-currencies-languages) ·
[Tests](#tests) ·
[Limitations](#limitations) ·
[Future work](#future-work) ·
[References](#references)

## Objectives

1. Find out which kind of recommender works on a small dataset, without fooling myself.
2. Serve the model that was evaluated, not a different one, and explain each recommendation truthfully.
3. Make the app usable by people in any country, without accounts and without API keys.

## Features

| Page | What it does |
|---|---|
| Home | The next film to watch, why, and more suggestions. New visitors pick a few films they like first. |
| Discover | Search and filter 9,742 films by title, genre and year. Search ignores accents and case. |
| Film | Facts, description, release date, budget and box office, similar films, how it fits your taste. |
| My taste | Everything the app knows about you, editable: likes, dislikes, favourite genres. |
| Compare models | The same likes given to up to four models, side by side. |
| Model insights | The result tables below as charts, with intervals and caveats. |
| Settings | Country, language, dollar converter, online details on or off, forget everything. |
| About | Data, method, references. |

The explanations are exact. An EASE score is a sum with one term per liked film, so "48% because of Star Wars:
Episode IV" is that term's share of the positive part of the score, not a story told afterwards.

| | |
|---|---|
| ![Film page with amounts converted to Algerian dinars](docs/screenshots/film.png) | ![Four models side by side](docs/screenshots/compare.png) |
| ![Model insights](docs/screenshots/insights.png) | ![Searching the country list](docs/screenshots/country-selector.png) |

Real posters need a free TMDB key (see [below](#optional-real-posters)). Without one, the app draws its own
posters from each film's genre, as in these screenshots.

## Architecture

```mermaid
flowchart LR
    subgraph offline [Experiments]
        ML[(MovieLens)] --> D[data.py<br/>time split per user]
        D -->|train + validation| T[experiments.py tune]
        T --> C[[selected_config.json]]
        C --> F[experiments.py final]
        D -->|test| F
        F --> R[(results/experiments)]
    end
    subgraph shared [Models]
        M[models.py<br/>fit_model, score_model] --- MM[recommenders.py<br/>collaborative.py<br/>fusion.py]
    end
    subgraph online [App]
        E[engine.py<br/>recommend, explain] --> A[Streamlit pages]
        I[i18n<br/>countries, formats, texts] --> A
        X[metadata.py, exchange.py<br/>cached, optional] --> A
    end
    T --- M
    F --- M
    M --- E
    C --> E
    R --> A
    W((Wikipedia, Wikidata,<br/>TMDB, exchange rates)) -.-> X
```

Three decisions shape it:

- **One code path.** Experiments and app call the same `fit_model` and `score_model`, with the same frozen
  configuration. The app fits on all ratings, because when serving there is nothing left to hold out. No accuracy
  figure shown in the app is computed from that fit.
- **Tuning cannot reach the test set.** `tune` loads train and validation only. `final` reads the frozen
  configuration and refuses a changed one after a test run, unless told explicitly.
- **The internet is optional.** Recommendations work offline. Descriptions and exchange rates are fetched only
  when a page needs them, cached on disk, and simply missing when a service is down.

<details>
<summary>Files</summary>

```
app/streamlit_app.py    entry point
app/views/              one file per page
app/ui/                 header, film cards, posters, charts, cookies, styles
src/data.py             download (checksum verified), load, split
src/recommenders.py     popularity, content, rating SVD, first hybrid
src/collaborative.py    like SVD, item neighbours, EASE, implicit ALS
src/fusion.py           four ways to combine models
src/models.py           one interface to fit, score and explain all of them
src/evaluate.py         metrics, bootstrap, permutation test, Holm correction
src/experiments.py      tune and final
src/engine.py           fitted models for the app, saved to disk
src/catalog.py          titles, years, search
src/metadata.py         TMDB, Wikidata and Wikipedia
src/i18n/               countries, currencies, formats, exchange rates, texts
results/*.csv           first version, kept as published
results/experiments/    everything quoted in this file
lessons/                the project explained step by step, in Arabic
DECISIONS.md            why things are the way they are
```

</details>

**Stack:** Python 3.12, NumPy, SciPy, pandas, scikit-learn, Streamlit, Altair, Babel, pycountry, pytest, Ruff.

## Install and run

Python 3.12 or newer. Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.data --download
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data --download
streamlit run app/streamlit_app.py
```

In the rest of this file `python` means the one in `.venv`. On Windows write `.venv\Scripts\python`. Activating the
environment also works, but PowerShell blocks `Activate.ps1` by default.

The app opens on http://localhost:8501. The first start fits the models, which took 10 to 20 seconds when measured, and
saves them to `data/processed/`. Later starts load the file.

### Reproduce the results

```
python -m src.experiments tune
python -m src.experiments final
```

`tune` takes one to two minutes and `final` about one. Both write to `results/experiments/`.

The first version's notebooks still run. They need Jupyter, which is not in `requirements.txt`. Running
`02_results.ipynb` overwrites the first version's tables in `results/`. Precision and recall of popularity, SVD and the
hybrid come out the same. Coverage and the content model do not, because ties are now ordered differently.

```
python -m pip install jupyter
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_results.ipynb
```

### Optional: real posters

Get a free key from [TMDB](https://www.themoviedb.org/settings/api) and set it as the environment variable
`TMDB_API_KEY`, or put it in `.streamlit/secrets.toml`, which git ignores:

```toml
TMDB_API_KEY = "your key"
```

## Dataset

[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/): 100,836 ratings and 3,683 tags by
610 users on 9,742 movies. It is free for research with citation, not for commercial use. Details in
[data/README.md](data/README.md).

Two properties matter for everything below:

- 59% of users gave all their ratings within one day. "Later" often means minutes later.
- Every user has at least 20 ratings, so nobody is dropped by the split.

## Models

| Name in the app | Method | Chosen settings |
|---|---|---|
| Popularity | Number of ratings of 4 or higher | minimum 20 |
| Content, first version | TF-IDF on genres and tags, cosine to the mean of the liked films | |
| Content | Genres and decade as separate weighted blocks | decade weight 0.3, no tags |
| Rating SVD | Truncated SVD of mean-centred star ratings (the first version's model) | 50 factors |
| Like SVD | Truncated SVD of a 0/1 matrix of likes (PureSVD, Cremonesi et al.) | 50 factors |
| Item neighbours | Cosine between films' likes, shrunk, nearest neighbours only (Sarwar et al.) | 100 neighbours, shrink 10 |
| **EASE** | One weight per pair of films, ridge regression with a closed-form solution (Steck) | λ = 100 |
| Implicit ALS | Weighted matrix factorisation where missing means "probably not" (Hu et al.) | 256 factors, λ = 10 |
| Hybrid | EASE and content, standardised per user, then added | content weight 0.02 |

A "like" is a rating of 4 or higher. The step from Rating SVD to Like SVD changes only the input, from stars to
likes, and raises validation NDCG@10 from 0.055 to 0.082. The task is to choose ten films, and which films people
chose to rate highly says more about that than how many stars each one got.

**Neural models were not tried.** With 610 users I had no reason to expect a gain, and published comparisons found
that well-tuned simple models often match or beat them (Dacrema et al., 2019; Rendle et al., 2020). That is a reason for
my priorities, not a result of this project.

## Evaluation

**Split.** Each user's ratings are sorted by time. The last 5 are the test set, the 5 before are validation, the
rest is training. A film counts as relevant if the user rated it 4 or higher. Films the user has already rated
are never recommended.

**Metrics.** NDCG@10 selects models, a choice made before the first run. Precision, recall, MAP, catalogue
coverage, genre diversity, novelty and average popularity are reported next to it, all in `results/experiments/`. 542 of 610 users have a relevant
film in the test set and are scored; the other 68 are skipped.

**Selection.** 96 settings of single models and 26 combinations were compared on validation. A more complex
model replaces a simpler one only if the 95% interval of its gain excludes zero. The best combination gained 0.0002
over EASE, interval [−0.00001, 0.0007], so EASE stayed. The ALS grid was extended twice, on validation, because the
best value sat at its edge. It still does, so ALS may have more to give.

**Statistics.** Paired bootstrap over users for intervals, sign-flip permutation tests for p-values, Holm
correction within each family of comparisons.

**How often the test set was used.** Once for the first version, once for this one after every choice was frozen.
The final run has since been repeated with the same configuration, to add the comparison against EASE and to check a
clean install, with identical numbers each time. Nothing was changed because of a test result. Implicit ALS scored a little higher than EASE on the test
set, and EASE is still the model in the app. Checks of the tie rule and the tag leak on the content model also read
the test set. No choice depended on them.

**Leak fixed.** 156 of the 3,683 tags were written after their author's training period (154) or on one of their
author's own held-out films (121; most are both). The first version trained on them. The effect was tiny, one correct
recommendation on validation and none on test, but only because the content model is weak.

**Ties fixed.** 82% of films have exactly the same genres and tags as another film, so content models give many
equal scores: for 73% of users there is a tie at tenth place. The first version left their order to the
sorting library. Now one random film order, fixed by the seed, decides for everybody. This alone
moves the first content model from the published 0.0015 to 0.0011 Precision@10 (8 correct recommendations against 6)
and from 20.6% to 12% coverage. The high coverage came from arbitrary choices between identical films, not from
variety.

## Results

Test set, 542 users. The interval is the 95% bootstrap interval of NDCG@10.

| Model | NDCG@10 | 95% interval | Precision@10 | Recall@10 | MAP@10 | Coverage | Mean popularity |
|---|---|---|---|---|---|---|---|
| Implicit ALS | 0.0627 | [0.051, 0.075] | 0.0292 | 0.0942 | 0.0337 | 6.8% | 122 |
| Like SVD | 0.0612 | [0.049, 0.074] | 0.0286 | 0.0875 | 0.0333 | 6.7% | 132 |
| Hybrid | 0.0608 | [0.049, 0.073] | 0.0282 | 0.0892 | 0.0323 | 6.0% | 139 |
| **EASE** (used in the app) | 0.0608 | [0.049, 0.073] | 0.0282 | 0.0892 | 0.0323 | 5.9% | 139 |
| Item neighbours | 0.0545 | [0.044, 0.065] | 0.0260 | 0.0851 | 0.0280 | 6.7% | 135 |
| Rating SVD (first version) | 0.0426 | [0.033, 0.053] | 0.0190 | 0.0598 | 0.0229 | 7.0% | 132 |
| Popularity | 0.0408 | [0.031, 0.050] | 0.0177 | 0.0498 | 0.0223 | 1.2% | 214 |
| Content | 0.0043 | [0.002, 0.007] | 0.0024 | 0.0064 | 0.0018 | 13.4% | 16 |
| Content, first version | 0.0027 | [0.001, 0.005] | 0.0011 | 0.0040 | 0.0013 | 12.0% | 10 |

Mean popularity is the average number of training ratings of the recommended films.

What the paired tests support:

| Claim (NDCG@10) | Difference | 95% interval | p (Holm) |
|---|---|---|---|
| EASE beats popularity | +0.0200 | [0.0078, 0.0328] | 0.009 |
| EASE beats Rating SVD | +0.0182 | [0.0080, 0.0284] | 0.004 |
| Rating SVD beats popularity: **not supported** | +0.0018 | [−0.0093, 0.0135] | 0.76 |
| ALS beats EASE: **not supported** | +0.0019 | [−0.0033, 0.0071] | 1.00 |

None of ALS, Like SVD, item neighbours and the hybrid differs measurably from EASE with 542 users.

**New visitors.** Everybody who opens the app is unknown to the model. In a separate test, models were fitted
without a group of users, then given only 3, 5 or 10 of each person's likes:

| NDCG@10 | 3 likes | 5 likes | 10 likes |
|---|---|---|---|
| EASE | 0.049 | 0.051 | 0.056 |
| Implicit ALS | 0.052 | 0.054 | 0.058 |
| Rating SVD | 0.035 | 0.039 | 0.039 |
| Popularity | 0.042 | 0.042 | 0.042 |

**Popularity bias.** EASE found 153 of the 1,722 relevant films in the test set. 150 of them had at least 50
training ratings, 3 had between 10 and 49, and none had fewer. It recommends 5.9% of the catalogue. The accurate models
are all accurate on well-known films.

## What did not work

- **Combining models.** 26 combinations, including reciprocal rank fusion, weights that adapt to the length of a
  user's history, and re-ranking. None gave a measurable gain, and rank fusion with content made EASE much worse (0.060
  or lower against 0.096 on validation).
- **Tags.** The first version reported "a small, real gain" from adding tags to genres. It was 13 correct
  recommendations against 11, over 537 users, which is noise. Tuning now gives tags weight zero.
- **The first hybrid.** Its tuning chose 100% SVD, which I took as proof that content was useless. Part of the
  reason was scale. After min-max scaling, content scores still varied 6.7 times as much as SVD scores, so
  even a small share of content took over the ranking. With that fixed, content adds next to nothing, so the
  conclusion survives, for a better reason.

## Countries, currencies, languages

![The app in Arabic, right to left, with the country list open](docs/screenshots/arabic.png)

- All 249 countries and territories of ISO 3166-1, from pycountry. Names, currencies and formats come from Unicode
  CLDR through Babel. Search finds the local name, the English name, common older names and the currency code.
- English, Arabic (right to left), French, Spanish, Italian and German. Any language works
  with any country: words follow the language, numbers and dates follow the country.
- Real dollar amounts (budgets, box office) are converted on request with daily rates from
  [ExchangeRate-API](https://www.exchangerate-api.com). The original amount, the date of the rate and the source are
  always shown. There are no invented prices.
- The app may suggest a country from the browser's language and time zone. It never looks up an IP address and never
  switches by itself.
- Settings and likes are stored in two cookies in the visitor's browser and nowhere else. There are no accounts.
- Recommendations never depend on country, currency or language.

For 15 currencies CLDR shows no decimals although ISO 4217 defines them (the Hungarian forint, for example). The app
follows CLDR, because that is how prices are written there.

## Tests

```
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

259 tests, about half a minute, with no dataset and no network needed. They cover the split and the leakage rules,
metrics worked out by hand, EASE, ALS and item neighbours against direct textbook computations, the statistics, the test-set guard, every
country in every language, exchange-rate and metadata failures, and every page of the app in every language.

## Limitations

- **Small and old.** 610 users. Differences below roughly 0.01 NDCG@10 cannot be resolved, and there are no films
  after 2018.
- **Dislikes are untested.** In the app a dislike counts as the opposite of a like. The evaluation covers likes only,
  so the effect of dislikes on quality is unknown.
- **Offline only.** The metrics say whether a film was later rated highly, not whether a person would enjoy the
  recommendation. Only a test with real users can show that.
- **Time leaks between users.** The split is chronological for each user, not globally: about half of the training
  ratings are newer than the moment the median user's test period starts (Ji et al., 2023, study this problem). A stricter
  split with one date for everybody leaves only 28 users to score. EASE is ahead there too (0.122 against 0.097
  for popularity), but 28 users prove nothing.
- **Rare films are hardly ever recommended correctly**, and a film nobody rated never is.
- **Translations** of the interface were written with AI assistance and have not been reviewed by native speakers.
- **The TMDB path** is tested with simulated responses only, because no key was available to try it live.
- **Online details can be slow.** A film opened for the first time took 4 to 10 seconds to load its description.

## Future work

1. Repeat the evaluation on MovieLens 25M with one global split date. That addresses the two largest
   limitations at once.
2. Improve recommendations of less-known films, with plot texts as content features and popularity-aware ranking.
3. Extend the ALS grid beyond 256 factors, and compare a small neural model under the same protocol.
4. Have native speakers review the translations.
5. Ask real users.

## References

- F. M. Harper, J. A. Konstan (2015). The MovieLens Datasets: History and Context. *ACM TiiS* 5(4).
  [doi:10.1145/2827872](https://doi.org/10.1145/2827872)
- H. Steck (2019). Embarrassingly Shallow Autoencoders for Sparse Data. *WWW*.
  [doi:10.1145/3308558.3313710](https://doi.org/10.1145/3308558.3313710)
- Y. Hu, Y. Koren, C. Volinsky (2008). Collaborative Filtering for Implicit Feedback Datasets. *ICDM*.
  [doi:10.1109/ICDM.2008.22](https://doi.org/10.1109/ICDM.2008.22)
- P. Cremonesi, Y. Koren, R. Turrin (2010). Performance of Recommender Algorithms on Top-N Recommendation Tasks.
  *RecSys*. [doi:10.1145/1864708.1864721](https://doi.org/10.1145/1864708.1864721)
- B. Sarwar, G. Karypis, J. Konstan, J. Riedl (2001). Item-Based Collaborative Filtering Recommendation Algorithms.
  *WWW*. [doi:10.1145/371920.372071](https://doi.org/10.1145/371920.372071)
- Y. Koren, R. Bell, C. Volinsky (2009). Matrix Factorization Techniques for Recommender Systems. *Computer* 42(8).
  [doi:10.1109/MC.2009.263](https://doi.org/10.1109/MC.2009.263)
- G. V. Cormack, C. L. A. Clarke, S. Büttcher (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual
  Rank Learning Methods. *SIGIR*. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
- M. Ferrari Dacrema, P. Cremonesi, D. Jannach (2019). Are We Really Making Much Progress? A Worrying Analysis of
  Recent Neural Recommendation Approaches. *RecSys*.
  [doi:10.1145/3298689.3347058](https://doi.org/10.1145/3298689.3347058)
- S. Rendle, W. Krichene, L. Zhang, J. Anderson (2020). Neural Collaborative Filtering vs. Matrix Factorization
  Revisited. *RecSys*. [doi:10.1145/3383313.3412488](https://doi.org/10.1145/3383313.3412488)
- Y. Ji, A. Sun, J. Zhang, C. Li (2023). A Critical Study on Data Leakage in Recommender System Offline Evaluation.
  *ACM TOIS* 41(3). [doi:10.1145/3569930](https://doi.org/10.1145/3569930)
