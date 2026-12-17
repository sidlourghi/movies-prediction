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
