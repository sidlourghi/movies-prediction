# CLAUDE.md

Movie Mind: a simple movie recommender built with pandas and scikit-learn, with an honest offline evaluation and a small local app. A side project for AI / Data Science master's applications in Italy (2027/2028).

Read this whole file before doing anything. Then read `PROGRESS.md` (create it if missing) and continue from where it stops.

---

## 0. Working mode: full autonomous build

- **Claude builds the whole project**, every task in section 5, in order, **without stopping for approval between phases**.
- When a decision is needed and this file doesn't fix it, pick the simplest reasonable option, note it in `DECISIONS.md` (2–3 lines) and keep going.
- **Stop and tell the student only if** the dataset link fails, or an error is still unsolved after 3 genuinely different attempts.
- After each phase: run the tests, update `PROGRESS.md`, commit, move on.
- When everything is done, write the lessons (section 8). The build isn't finished without them.
- Talk to the student in **Arabic**. Code, comments and README in **English**.

---

## 1. The student

- 3-year Computer Science licence (Algeria). Knows Python, pandas, NumPy, Matplotlib, scikit-learn, SQL.
- Has done classical ML (churn prediction, cross-validation, GridSearchCV).
- Will be asked about this project in interviews, so everything must be simple enough to explain.

---

## 2. Hard constraints

- **Local only, no accounts.** No Kaggle, no TMDB API, no cloud, no paid APIs, no LLMs. The only download is the MovieLens zip (direct link, no sign-up).
- **CPU only.** Everything runs in minutes on a normal laptop. No GPU, no deep learning.
- **Small:** whole project under about 800 lines of Python; data under 100 MB.
- **Results must be real.** Never write a number into the README, lessons or CV line that the code didn't produce. Use `[TBD]` until it exists.
- The test set is used **once**, at the end (task 3.4). Tuning uses the validation set only.

---

## 3. Data

```bash
mkdir -p data/raw
curl -L -o data/raw/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip data/raw/ml-latest-small.zip -d data/raw/
```

- Files used: `ratings.csv`, `movies.csv`, `tags.csv`.
- Record the download date, file sizes and row counts in `data/README.md`. Mention the MovieLens license (citation required, no commercial use) and cite Harper & Konstan (2015).
- `data/raw/` is git-ignored.
- **Series:** MovieLens has movies only. Don't add series; list it under "What I'd do next" in the README.

---

## 4. Layout and fixed decisions

```
movie-mind/
├── CLAUDE.md
├── PROGRESS.md
├── DECISIONS.md
├── README.md
├── LESSONS.md
├── lessons/
├── requirements.txt        # pandas, numpy, scikit-learn, scipy, matplotlib, streamlit, pytest, ruff
├── config.yaml
├── data/                   # raw/ git-ignored; README.md committed
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_results.ipynb
├── src/
│   ├── data.py             # load, clean, split
│   ├── recommenders.py     # popularity, content-based, SVD, hybrid
│   └── evaluate.py         # precision@k, recall@k, coverage, run_evaluation
├── app/streamlit_app.py
├── tests/
│   ├── test_split.py
│   └── test_metrics.py
└── results/
    ├── metrics.csv
    └── figures/
```

**Fixed decisions**
- **Relevant movie** = rated 4.0 or higher.
- **Split (time-based, per user):** sort each user's ratings by timestamp. Last 5 → test, the 5 before → validation, the rest → train. Every user in `ml-latest-small` has at least 20 ratings, so all users stay.
- **Recommendations:** top 10 per user, never including movies the user already rated in train.
- **Metrics:** Precision@10, Recall@10 (on relevant held-out movies), catalog coverage (share of movies recommended to at least one user). Users with no relevant held-out movie are skipped for precision/recall; report how many.
- **Seed:** 42.

**The four recommenders** (each a few plain functions in `recommenders.py`)
1. **Popularity:** movies with the most ratings ≥ 4 in train (minimum 20 ratings). The baseline.
2. **Content-based:** text per movie = genres + its tags (lowercased, joined). `TfidfVectorizer` → user profile = mean of the TF-IDF vectors of the movies the user rated ≥ 4 in train → cosine similarity with every movie.
3. **Collaborative (SVD):** user × movie matrix from train, centred by each user's mean, as a `scipy.sparse` matrix → `TruncatedSVD`. Predicted score = reconstruction + user mean. Tune `n_components` in {10, 20, 50, 100} on validation.
4. **Hybrid:** `alpha * svd_score + (1 - alpha) * content_score`, each min-max normalised per user. Tune `alpha` in {0, 0.25, 0.5, 0.75, 1} on validation.

**Explanation in the app:** for each recommended movie, show "Because you liked X", where X is the movie the user liked that is most similar to it (content cosine similarity).

---

## 5. Task list (Claude does all of it, in order)

### Phase 0: setup
- **0.1** Skeleton, `.gitignore`, `requirements.txt`, `config.yaml`, `PROGRESS.md`, `DECISIONS.md`, `git init`, ruff hook (section 9).

### Phase 1: data and EDA
- **1.1** Download (section 3). `data.py`: loading, the time-based split, saving the splits to `data/processed/`.
- **1.2** `01_eda.ipynb`: rating distribution, ratings per user and per movie (long tail, log scale), most common genres, sparsity of the matrix (one number), short written observations.
- **1.3** `tests/test_split.py`: no rating appears in two splits; for each user, every test timestamp is ≥ every validation timestamp ≥ every train timestamp.

### Phase 2: recommenders
- **2.1** Popularity and content-based.
- **2.2** SVD and hybrid.
- **2.3** Quick sanity check in a notebook cell: recommendations for 2 example users next to the movies they liked.

### Phase 3: evaluation
- **3.1** `evaluate.py`: Precision@10, Recall@10, coverage.
- **3.2** `tests/test_metrics.py`: hand-made tiny cases with known answers (e.g. 3 of 10 recommended are relevant → precision 0.3).
- **3.3** Tune `n_components` and `alpha` on validation. Save the tuning results and a small plot.
- **3.4** Final run on test, once, with the tuned settings. Save `results/metrics.csv`.
- **3.5** `02_results.ipynb`: comparison table and bar chart; the tuning plots; a popularity-bias check (average popularity of recommended movies per method); notes on which method wins and why; anything that didn't work.

### Phase 4: app
- **4.1** `streamlit_app.py`: search and pick 3–10 movies you like → top 10 from the hybrid model, with "Because you liked X" for each. For a new user who isn't in the training data, build the profile from the picked movies (content-based part) and fold them into SVD by projecting the picked-movies vector with the trained SVD components. Runs on `localhost` only.
- **4.2** If a browser tool is available, open `localhost:8501`, try it, save a screenshot to `results/figures/app.png`.

### Phase 5: write-up and checks
- **5.1** README (section 7).
- **5.2** All tests pass; notebooks run top to bottom.
- **5.3** Fresh-clone test: clone into a temp folder, follow the README, fix what breaks.
- **5.4** If available, a fresh-context review subagent checks the repo against sections 2, 4 and 6. Fix what it finds.
- **5.5** Fill the CV line (section 10).

### Phase 6: lessons
- **6.1** `LESSONS.md` and `lessons/` (section 8).

---

## 6. Making it read like a student's work

**Code**
- Plain functions, no classes unless really needed. No frameworks beyond the stack in section 4.
- Comment only where a decision needs explaining ("centre by user mean so harsh and generous raters are comparable"). No comment on every line, no `# Step 1:` banners.
- Normal names (`train_df`, `user_profile`, `scores`). One-line docstrings. No try/except everywhere.
- Each file under about 200 lines.
- Keep things that didn't work in the notebooks with a short note.

**Writing**
- First person ("I", "I tried"), short and specific.
- Avoid: *comprehensive, robust, seamless, leverage, delve, cutting-edge, state-of-the-art, showcase, harness, unlock, it's worth noting, furthermore, moreover*.
- No emoji anywhere, no badge walls, no marketing tone.
- Limitations stated plainly (small dataset, offline evaluation only, movies only, popularity bias).

**Git**
- Commit after each finished task, short lowercase messages (`add time-based split`, `tune svd components on validation`). Never backdate or invent history.
- Don't `git push` or create a GitHub repo; the student does that.

---

## 7. README outline

1. What this is (2–3 sentences) and the main result
2. Results table: Popularity / Content-based / SVD / Hybrid: Precision@10, Recall@10, coverage
3. How I evaluated it (time-based split, what counts as relevant) and why a random split would be too optimistic
4. Data
5. The four methods (short, one paragraph each)
6. Popularity bias: what I found
7. App screenshot
8. What didn't work
9. Limitations
10. How to run
11. What I'd do next (series data, implicit-feedback models, a neural model, online A/B testing)
12. References: Harper & Konstan 2015 (MovieLens); Koren, Bell & Volinsky 2009 (matrix factorization)

---

## 8. Lessons (write after everything else)

A short course in **Arabic** (technical terms in English) built on this project's own code and real results.

`LESSONS.md`: the order, time per lesson, a checklist.

Every lesson in `lessons/` has the same parts:
1. **الهدف**
2. **الفكرة ببساطة** (with an everyday example)
3. **الرياضيات اللازمة** (only what's needed, with a tiny worked example in numbers)
4. **أين هي في المشروع** (file, function, key lines explained)
5. **ماذا حدث في مشروعك** (real numbers from `results/`)
6. **تمرين عملي** (a small change to make yourself, and what to expect)
7. **أسئلة مقابلة** with model answers inside `<details>`

**Lessons:**
- `00_overview.md`: the project in one page.
- `01_data_and_split.md`: MovieLens, sparsity, the long tail, why a time-based split, why the test set is used once.
- `02_popularity_and_content.md`: the popularity baseline, TF-IDF, cosine similarity, user profiles.
- `03_svd.md`: the user × movie matrix, mean-centring, what SVD does (with a 3×3 example), latent factors, choosing `n_components`.
- `04_hybrid_and_cold_start.md`: blending scores, normalisation, tuning `alpha`, how the app handles a new user.
- `05_evaluation.md`: Precision@k, Recall@k, coverage, popularity bias, the limits of offline evaluation.
- `06_app_and_github.md`: the Streamlit app, reproducibility, publishing on GitHub step by step.
- `07_interview_prep.md`: all questions from section 11 with answers based on the real results, a 1-minute spoken summary, the weak points and how to talk about them.
- `08_make_it_yours.md`: a one-week plan: files to read in order, exercises, README parts to rewrite in your own words.

Each lesson readable in 20–40 minutes.

---

## 9. Claude Code setup

`.claude/settings.json`:

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [{ "type": "command", "command": "ruff format . && ruff check --fix . || true" }]
      }
    ]
  }
}
```

Slash commands (`.claude/commands/`), for after the build:
- `quiz.md`: "Ask me 3 interview questions about this project, one at a time, in Arabic. Wait for my answer, then correct me."
- `explain.md`: "Explain the file or function I name, line by line, in simple Arabic."

---

## 10. CV line (real numbers only)

> **Movie Mind: Movie Recommender** (pandas, scikit-learn, Streamlit). Built and compared popularity, content-based (TF-IDF), collaborative (truncated SVD) and hybrid recommenders on MovieLens with a time-based evaluation: hybrid reached [X] Precision@10 vs [Y] for the popularity baseline. Analysed popularity bias and built a local app that explains each recommendation. [GitHub link]

---

## 11. Interview questions (the lessons must answer all of them)

1. Why a time-based split instead of a random one?
2. What's the difference between content-based and collaborative filtering? When does each fail?
3. What does SVD find in the rating matrix? Why centre by user mean?
4. Why Precision@10 and Recall@10 instead of accuracy or RMSE?
5. Did your model beat the popularity baseline? By how much, and why is that baseline hard to beat?
6. What is popularity bias, and what did you find?
7. How does your app handle a new user?
8. What are the limits of offline evaluation?
9. What would you do next?

---

## 12. Don'ts

- No accounts, APIs, cloud, GPU, deep learning or LLMs.
- No features outside this plan.
- No invented numbers, references or git history.
- Don't use the test set more than once.
- Don't push to GitHub.
- Don't finish without the lessons.
