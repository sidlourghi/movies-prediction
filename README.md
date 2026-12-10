# Movie Mind

A small movie recommender built on MovieLens with pandas and scikit-learn. I
compare four recommenders - popularity, content-based, collaborative (SVD)
and a hybrid - with a time-based offline evaluation, and wrap the result in
a local Streamlit app. Side project for AI/Data Science master's
applications.

**Main result:** on the test set, the tuned SVD/hybrid reaches 0.0190
Precision@10 against 0.0177 for the popularity baseline - a real but small
improvement. The hybrid's tuned `alpha` came out at 1.0, meaning validation
preferred SVD alone over blending in the content model; see "What didn't
work" below.

## Results

Final run on the test set, used once, with settings tuned on validation
(`n_components=50`, `alpha=1.0`). 542 of 610 users had at least one relevant
held-out movie and were scored; 68 were skipped.

| method | Precision@10 | Recall@10 | coverage |
|---|---|---|---|
| Popularity | 0.0177 | 0.0498 | 0.012 |
| Content-based | 0.0015 | 0.0048 | 0.206 |
| SVD | 0.0190 | 0.0598 | 0.071 |
| Hybrid | 0.0190 | 0.0598 | 0.071 |

(SVD and Hybrid match because the tuned `alpha` is 1.0 - see below.)

## How I evaluated it

**Split:** for each user, sort their ratings by time. The last 5 go to test,
the 5 before that to validation, the rest to train. Every user in
`ml-latest-small` has at least 20 ratings, so no one is dropped.

**Relevant** = rated 4.0 or higher. **Candidates** always come from train
only; "already seen" (excluded from recommendations) means train when
scoring against validation, and train + validation when scoring against
test, since by then the user has really seen those too.

A random split would be too optimistic: it lets a model see ratings from
*after* the ones it's tested on, which is information no real recommender
would have at the time it actually has to recommend something. A
time-based split keeps the evaluation honest about what a user has and
hasn't rated yet.

The test set is touched exactly once, in `notebooks/02_results.ipynb`, after
all tuning is done on validation.

## Data

[MovieLens ml-latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip):
100,836 ratings, 610 users, 9,742 movies, 3,683 tags. See `data/README.md`
for the download date, file sizes, and the license (research use, citation
required - [Harper & Konstan, 2015](https://doi.org/10.1145/2827872)).
MovieLens has movies only, not series.

## The four methods

**Popularity.** Counts ratings >= 4.0 per movie in train, with a minimum of
20 such ratings to filter out movies with too little support, and
recommends the same most-liked movies to everyone. The baseline every other
method has to beat, and a hard one, because popular movies really are liked
by a lot of people.

**Content-based.** Each movie's text is its genres plus its tags, lowercased
and joined, turned into a TF-IDF vector. A user's profile is the mean
TF-IDF vector of the movies they rated >= 4.0 in train; recommendations are
the movies with the highest cosine similarity to that profile.

**Collaborative (SVD).** Build the user x movie ratings matrix from train
as a sparse matrix, centred by each user's mean rating (so a harsh and a
generous rater become comparable), then run `TruncatedSVD`. The predicted
score is the reconstruction plus the user's mean back. `n_components` was
tuned over {10, 20, 50, 100} on validation; 50 won.

**Hybrid.** `alpha * svd_score + (1 - alpha) * content_score`, each
min-max normalised per user first. `alpha` was tuned over {0, 0.25, 0.5,
0.75, 1} on validation; 1.0 won, which in this case means the hybrid is
just SVD - content pulled precision down at every blend tried.

## Popularity bias

Average number of train ratings of the movies each method recommends at
test time (higher = recommending more mainstream movies):

| method | avg train ratings of recommended movies |
|---|---|
| Popularity | 214.0 |
| Content-based | 9.7 |
| SVD / Hybrid | 131.7 |

Popularity, unsurprisingly, only recommends heavily-rated movies - its
coverage is 1.2% of the catalog. Content-based swings the other way: low
average popularity and the highest coverage (20.6%), because a TF-IDF
profile can surface a niche movie as long as its genres and tags match.
SVD lands in between: it beats the popularity baseline on precision while
still drawing on a wider slice of the catalog (7.1% coverage) than
popularity does.

## App screenshot

No browser automation tool was available in this environment, so no
screenshot was taken. The app was verified by running
`streamlit run app/streamlit_app.py` locally and confirming it serves on
`localhost:8501` (see `DECISIONS.md`).

## What didn't work

A real ablation in `02_results.ipynb` checks whether adding tags to the
content model (on top of genres) actually helps: genres-only scored 0.0020
Precision@10 on validation, genres + tags scored 0.0024. A small, real gain,
kept.

The bigger non-result: tuning `alpha` on validation moved monotonically
toward 1.0 (pure SVD) at every step. The content-based scores just aren't
good enough on their own to improve the blend, even at a small weight. The
hybrid as actually tuned doesn't do anything content-based does - it's
honestly just the SVD model with an extra tuning step that picked the
corner of its own range.

## Limitations

- Small dataset (100k ratings, 610 users): the numbers above would move
  around on a different split or a larger dataset.
- Offline evaluation only - precision/recall against held-out ratings don't
  capture whether a user would actually watch and enjoy what's
  recommended, only whether they happened to also rate it highly.
- Movies only, no series.
- Popularity bias: SVD and the hybrid narrow the catalog they draw from
  compared to content-based, trading coverage for precision.
- Content features are limited to genres and sparse per-movie tags; no
  plot text or other metadata.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data/raw
curl -L -o data/raw/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip data/raw/ml-latest-small.zip -d data/raw/

python -m src.data          # builds data/processed/{train,val,test}.csv
pytest                      # tests/test_split.py, tests/test_metrics.py

# notebooks/01_eda.ipynb and notebooks/02_results.ipynb regenerate results/*
pip install jupyter  # not a project dependency, only needed to run the notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_results.ipynb

streamlit run app/streamlit_app.py
```

If `curl` fails the TLS check against `files.grouplens.org` with "unable to
get local issuer certificate", the server just isn't sending its
intermediate certificate - see `DECISIONS.md` for the one-line fix
(download `http://repository.emsign.com/certs/EEEMIncommonOVG2C.crt` and
pass it to `curl --cacert`).

## What I'd do next

- Series data, not just movies.
- An implicit-feedback model (e.g. ALS on watch/rate events instead of
  explicit ratings).
- A small neural model (two embedding tables + a dot product) to see if it
  beats SVD by more than tuning noise.
- Online A/B testing - offline precision/recall is a proxy, not the real
  thing.

## References

- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
  History and Context. *ACM Transactions on Interactive Intelligent
  Systems (TiiS)* 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
- Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. Matrix Factorization
  Techniques for Recommender Systems. *IEEE Computer* 42, 8: 30-37.
