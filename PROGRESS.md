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
- [x] 5.4 fresh-context review (general-purpose subagent checked sections 2/4/6 - no deviations found, see git log for the commit)
- [x] 5.5 CV line (below)
- [x] 6.1 LESSONS.md + lessons/ (00 through 08, all 9 files)

## CV line (task 5.5, real numbers from results/metrics.csv)

> **Movie Mind: Movie Recommender** (pandas, scikit-learn, Streamlit). Built
> and compared popularity, content-based (TF-IDF), collaborative (truncated
> SVD) and hybrid recommenders on MovieLens with a time-based evaluation:
> hybrid reached 0.019 Precision@10 vs 0.018 for the popularity baseline.
> Analysed popularity bias and built a local app that explains each
> recommendation. [GitHub link]
