# Decisions

Small calls not fully pinned down by the project spec. Newest at the bottom.

- Dataset download: files.grouplens.org serves a cert chain missing its
  intermediate (InCommon OVG2C). Fetched the intermediate from its AIA URL
  and verify against that instead of disabling TLS verification.
- Added `pyyaml` to requirements.txt (needed to read `config.yaml`, not
  listed in the original spec but required for the file to be more than
  decoration).
- `data/raw/` and `data/processed/` are both git-ignored. Both regenerate
  from the downloadable zip via `src/data.py`; no reason to commit derived
  CSVs for a dataset this small to download.
- Popularity "minimum 20 ratings" = minimum 20 ratings with rating >= 4.0
  (the thing being counted for the popularity score itself), not 20 ratings
  total.
- Candidate movies at evaluation time: fit everything on train only.
  "Already seen" to exclude from recommendations = everything the user has
  rated *before* the window being evaluated: train only when evaluating
  against validation, train + validation when evaluating against test.
  Otherwise validation-rated movies would be recommendable (and scorable as
  hits or misses) at test time, when the user has really already seen them.
- Coverage denominator = number of distinct movies in the train set (the
  pool every recommender is allowed to draw from), not all of movies.csv.
- App's hybrid alpha and SVD n_components are hardcoded from the validation
  tuning in `02_results.ipynb` rather than read from `results/tuning_*.csv`
  at startup - one less moving part, and they only change if re-tuned.
- Task 4.2 (browser screenshot of the app) is conditional on "if a browser
  tool is available" - none is available in this environment, so it's
  skipped. Verified the app runs and renders (curl to localhost:8501 -> 200)
  instead.
- `jupyter`/`nbconvert` are not in requirements.txt - section 4 fixes that
  file's contents, and neither `src/`, `tests/`, nor the app ever import
  jupyter. README's "How to run" installs it separately, right before the
  two lines that actually need it.
- Added `pytest.ini` with `pythonpath = .`. Found by actually re-running
  the fresh-clone test with the bare `pytest` command the README tells a
  student to type (not `python -m pytest`, which was masking this): without
  it, `tests/` can't import `src` at all (`ModuleNotFoundError: No module
  named 'src'`) because there's no package install and no `__init__.py`
  tying the two together. This is the root-cause fix, not a workaround -
  one line, no changes to how `src/` or `tests/` are written.
- `app/streamlit_app.py`'s movie picker only lists movies present in train
  (`movie_ids`), not all of `movies.csv`. 212 movies are in `movies.csv` but
  never rated in train, so they have no TF-IDF row position and no SVD
  column; letting a user pick 3 of those produced a NaN profile (division
  by zero in `content_scores_for_picks`) and garbage recommendations. Fixed
  by restricting the picker's own option list instead of adding a guard
  clause after the fact.

## Second version

Superseded from the list above: the certificate workaround (`python -m src.data --download` verifies the
connection with certifi's bundle and the file with a SHA-256), the hardcoded alpha and `n_components` in the app
(it reads `results/experiments/selected_config.json`), and the skipped screenshot.

**Evaluation**

- The per-user split and the 4.0 threshold stay as they were, so the two versions can be compared. Precision and
  recall of all four original methods were reproduced exactly before anything was changed.
- "Small but real improvement" over popularity is withdrawn. The paired tests give p = 0.63 on Precision@10 and
  p = 0.76 on NDCG@10.
- Tags written after a user's training period or on their own held-out films are dropped (156 of 3,683). The
  effect on the first content model is negligible: one correct recommendation on validation, none on test.
- Equal scores are ordered by one random film order, fixed by the seed. Not by film id: low ids are the most-rated
  films, which would add a hidden popularity signal. The published coverage came from an unstable sort. With the
  fixed order, content goes from 0.206 to 0.120 and SVD from 0.071 to 0.070. The same change moves the first content
  model from 0.0015 to 0.0011 Precision@10, which is 8 correct recommendations against 6. Other seeds give 0.119 to 0.120
  for content. A different random order for each user would give 0.215, so coverage of a model with many ties
  says more about the tie rule than about the model.
- "Tags help the content model" is withdrawn: 13 correct recommendations against 11 over 537 users is noise.
- NDCG@10 selects models because it uses the order of the list. Fixed before the first run.
- A more complex model must beat the simpler one with a 95% interval that excludes zero. The hybrid did not
  (+0.0002), so EASE is deployed.
- The ALS grid was widened twice because its best point sat on the edge. Both moves used validation only. The
  winner is still at the largest number of factors.
- This is the second use of the test set. `final` refuses to run if the configuration changed after a test run,
  unless `--allow-new-config` is passed.
  It was run a second time, unchanged, to add the comparison against EASE. All other numbers were identical.
- ALS scored higher than EASE on the test set (p = 0.48 before correction). Switching now would be choosing on
  the test set.
- The ALS solver uses one thread. Spreading thousands of tiny solves over 16 threads made the first start of the app
  take minutes when other programs were busy. With one thread it took 5 seconds on the same busy computer and gives the same
  results.
- No neural model. It needs PyTorch, the dataset has 610 users, and the literature gives little reason to expect
  a gain here. Listed as future work, not as a finding.

**App**

- The app fits the frozen configuration on all ratings. Metrics shown in the app are read from
  `results/experiments/`, never computed from that fit.
- Films are identified by id. The first version matched on title, and five titles belong to two films each.
- Every film can be opened. One without training data simply has no similar films.
- Settings and likes live in two cookies. No accounts, no database, nothing stored on the server.
- A dislike enters the models as the opposite of a like. MovieLens has no dislikes to test this on, only low ratings,
  so it is listed as a limitation.
- The README does not use `Activate.ps1`: Windows PowerShell blocks scripts unless its policy was changed.
- Posters are drawn from genre and film id, because MovieLens has no images and Wikipedia's posters are not
  free to reuse. With a TMDB key the original ones are shown.
- `app/ui/theme.css` relies on Streamlit's internal element names. That is why the version is pinned. Look at the pages
  after upgrading.
- Fonts are served locally, so opening the app contacts no font service. Licences are in
  `app/static/fonts/LICENSES.md`.

**Countries and currencies**

- pycountry for the ISO 3166-1 list, CLDR (Babel) for names, currencies and formats. Typed in by hand: which
  currency comes first in seven countries with several, and older names for search.
- 15 currencies have no decimals in CLDR but 2 or 3 in ISO 4217: AFN, ALL, COP, HUF, IDR, IQD, IRR, KPW, LAK,
  LBP, MGA, MMK, SOS, SYP, YER. The app follows CLDR, which describes how people write prices.
- The suggested country uses the browser's language region first, then the time zone. Windows reports Algiers as
  Africa/Lagos, so the time zone alone suggested Nigeria. It is only a suggestion.
- Exchange rates come from ExchangeRate-API's open endpoint: no key, daily, caching allowed, attribution
  required. Without a rate there is no conversion.
