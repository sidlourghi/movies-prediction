# Progress

- [x] 0.1 skeleton, .gitignore, requirements.txt, config.yaml, ruff hook
- [x] 1.1 download + src/data.py (load, split, save)
- [x] 1.2 01_eda.ipynb
- [x] 1.3 tests/test_split.py
- [x] 2.1 popularity + content-based
- [x] 2.2 svd + hybrid
- [x] 2.3 sanity check (in 02_results.ipynb: 2 example users, liked vs recommended)
- [x] 3.1 src/evaluate.py
- [x] 3.2 tests/test_metrics.py
- [x] 3.3 tune n_components, alpha on validation
- [x] 3.4 final test run -> results/metrics.csv
- [x] 3.5 02_results.ipynb
- [x] 4.1 streamlit_app.py
- [x] 4.2 screenshot - skipped, no browser tool available (noted in DECISIONS.md); verified app serves 200 and renders instead
- [x] 5.1 README
- [x] 5.2 tests pass, notebooks run top to bottom
- [x] 5.3 fresh-clone test - first pass used `python -m pytest` and missed that bare `pytest` (what the README says) couldn't find `src`; re-ran strictly against the README's own commands, caught it, added `pytest.ini`, also fixed a real NaN bug in the app's movie picker, re-verified clean end to end (download w/ cert fix, split, tests, both notebooks, app)
- [x] 5.4 review against the project spec - no deviations found
- [x] 5.5 CV line (below)
- [x] 6.1 LESSONS.md + lessons/ (00 through 08; 07 was removed later)

## Second version

- [x] audit: first results reproduced, tag leak, unstable ties and the unsupported claim found
- [x] like SVD, item neighbours, EASE, implicit ALS, structured content, four ways to combine models
- [x] tuning on validation, frozen configuration, one final comparison with intervals and corrected tests
- [x] app with eight pages, countries, currencies, six languages, film details
- [x] tests for all of it, README, decisions and lessons corrected
- [ ] native speakers review the translations
- [ ] TMDB tried with a real key
- [ ] larger dataset with one global split date

## CV line (numbers from results/experiments/test_models.csv and test_comparisons.csv)

> **Movie Mind: Movie Recommender** (Python, scikit-learn, SciPy, Streamlit). Compared nine recommenders on
> MovieLens with a chronological split per user, confidence intervals and corrected significance tests. EASE
> reached 49% higher NDCG@10 than the popularity baseline (0.061 against 0.041, p = 0.009). Found and fixed a
> data leak and an unsupported claim in my own first version. Built an app in six languages that explains each
> recommendation exactly. [GitHub link]

The earlier line, "hybrid reached 0.019 Precision@10 vs 0.018 for the popularity baseline", should not be used.
The numbers are right, but the difference is not statistically distinguishable from zero (p = 0.63).
