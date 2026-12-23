# Data

Dataset: [MovieLens ml-latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip),
first downloaded 2026-12-10. To get it:

```
python -m src.data --download
```

This checks the SHA-256 of the zip against `config.yaml`, unpacks it to `data/raw/` and writes the three splits to
`data/processed/`.

| file | rows | size |
|---|---|---|
| ratings.csv | 100,836 | 2.4 MB |
| movies.csv | 9,742 | 484 KB |
| tags.csv | 3,683 | 116 KB |
| links.csv | 9,742 | 196 KB |

610 users, 9,724 distinct rated movies. Every user has at least 20 ratings
(checked, not assumed), which is why the time-based split below can afford
to spend ratings on a test and a validation tail per user.

`links.csv` holds the IMDb and TMDB ids. The app uses them to look up descriptions; no model sees them.

## License

MovieLens data is free for research use. Commercial use is not permitted
without permission from GroupLens. Any publication using this data must
cite:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
> History and Context. ACM Transactions on Interactive Intelligent Systems
> (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

`data/raw/`, `data/processed/` and `data/cache/` (saved web answers) are git-ignored and can be deleted at any time.
