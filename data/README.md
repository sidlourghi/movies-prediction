# Data

Dataset: [MovieLens ml-latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip),
downloaded 2026-12-10.

| file | rows | size |
|---|---|---|
| ratings.csv | 100,836 | 2.4 MB |
| movies.csv | 9,742 | 484 KB |
| tags.csv | 3,683 | 116 KB |
| links.csv | 9,742 | 196 KB |

610 users, 9,724 distinct rated movies. Every user has at least 20 ratings
(checked, not assumed), which is why the time-based split below can afford
to spend ratings on a test and a validation tail per user.

`links.csv` is not used.

## License

MovieLens data is free for research use. Commercial use is not permitted
without permission from GroupLens. Any publication using this data must
cite:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
> History and Context. ACM Transactions on Interactive Intelligent Systems
> (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

`data/raw/` and `data/processed/` are git-ignored; run `src/data.py` (see
the main README) to regenerate them from this zip.
