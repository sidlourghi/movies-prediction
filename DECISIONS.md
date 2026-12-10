# Decisions

Small calls not fully pinned down by CLAUDE.md. Newest at the bottom.

- Dataset download: files.grouplens.org serves a cert chain missing its
  intermediate (InCommon OVG2C). Fetched the intermediate from its AIA URL
  and verify against that instead of disabling TLS verification.
- Added `pyyaml` to requirements.txt (needed to read `config.yaml`, not
  listed in CLAUDE.md section 4 but required for the file to be more than
  decoration).
- `data/raw/` and `data/processed/` are both git-ignored. Both regenerate
  from the downloadable zip via `src/data.py`; no reason to commit derived
  CSVs for a dataset this small to download.
- Popularity "minimum 20 ratings" = minimum 20 ratings with rating >= 4.0
  (the thing being counted for the popularity score itself), not 20 ratings
  total.
- Candidate movies at evaluation time: fit everything on train only, but at
  both validation and test time exclude movies the user already rated in
  train OR validation (not just train). Otherwise validation-time "already
  seen" movies would be recommendable at test and wrongly scored as misses.
  Applied identically during tuning (validation) and the final run (test).
- Coverage denominator = number of distinct movies in the train set (the
  pool every recommender is allowed to draw from), not all of movies.csv.
