"""House posters: flat, screen-print style art for every movie, drawn from its genre and id.

MovieLens has no images and most visitors have no TMDB key, so a wall of grey placeholders would be the
normal state of the app. Instead each genre has a motif and inks, and the movie id decides the variation:
the same movie always gets the same poster, offline.
"""

import math
import random
from html import escape
from urllib.parse import quote

# The rarer genre says more about a movie than Drama or Comedy, so it picks the motif.
GENRE_PRIORITY = (
    "Film-Noir", "Western", "War", "Musical", "Animation", "Horror", "Sci-Fi", "Documentary", "Mystery",
    "Fantasy", "Children", "Romance", "Crime", "Adventure", "Action", "Thriller", "Comedy", "Drama", "IMAX",
)  # fmt: skip

# paper, first ink, second ink, title ink
INKS = {
    "Film-Noir": ("#23262E", "#E9E4D4", "#8C97A3", "#F5F0E1"),
    "Western": ("#E9B872", "#A63D2F", "#5B2333", "#3B1722"),
    "War": ("#8A8F5C", "#2F3B2B", "#E4D9A8", "#1E271B"),
    "Musical": ("#F4C6D0", "#D6336C", "#3B2A78", "#2C1E5C"),
    "Animation": ("#7FD1C7", "#FF7A59", "#FFF1C9", "#14474A"),
    "Horror": ("#5A1220", "#F0E2C8", "#D7263D", "#F7ECD6"),
    "Sci-Fi": ("#27348B", "#F7A072", "#9AD1F2", "#EAF4FF"),
    "Documentary": ("#D9D4C5", "#38618C", "#E4572E", "#1F2E3D"),
    "Mystery": ("#3C2A5E", "#E8C547", "#A78BCB", "#F6EBC4"),
    "Fantasy": ("#1F5C57", "#F3D27A", "#8FD6B4", "#F8EFD0"),
    "Children": ("#FFD25A", "#2E86AB", "#E4572E", "#17405A"),
    "Romance": ("#F6B8A6", "#D1495B", "#7A2E4D", "#571C38"),
    "Crime": ("#C9CCC4", "#1F2A36", "#C8102E", "#18212B"),
    "Adventure": ("#F0D9A0", "#2A7F62", "#E07A3F", "#1D4A3C"),
    "Action": ("#E4572E", "#FFE0A3", "#7A1F1F", "#FFF3DA"),
    "Thriller": ("#2C4A52", "#E6EBE0", "#ED6A5A", "#F4F1DE"),
    "Comedy": ("#F9C846", "#F45D48", "#FFF6DE", "#4A2511"),
    "Drama": ("#B8C4BB", "#40576B", "#E08E45", "#22313F"),
    "IMAX": ("#4C6E91", "#F2E9DC", "#1B2A3A", "#FDF7EC"),
}
ART_HEIGHT = 200  # of 300; the rest belongs to the title
DEFAULT_INKS = ("#A9B4BC", "#2F4858", "#F0E6D2", "#1D2C36")


def main_genre(genres) -> str | None:
    return next((genre for genre in GENRE_PRIORITY if genre in genres), None)


def _circle(x, y, r, fill, extra=""):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" {extra}/>'


def _rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" {extra}/>'


def _polygon(points, fill):
    text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{text}" fill="{fill}"/>'


def _motif(genre: str | None, a: str, b: str, paper: str, rng: random.Random) -> str:
    """Art for the upper two thirds of a 200 x 300 sheet."""
    x, y = 100 + rng.uniform(-22, 22), 98 + rng.uniform(-14, 14)
    if genre == "Sci-Fi":
        rings = "".join(
            f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="none" stroke="{b}" stroke-width="2.5"/>'
            for r in range(48, 48 + 17 * rng.randint(3, 6), 17)
        )
        angle = rng.uniform(0, 2 * math.pi)
        planet = _circle(
            x + 82 * math.cos(angle), y + 82 * math.sin(angle), rng.uniform(7, 14), b
        )
        return rings + _circle(x, y, 34, a) + planet
    if genre == "Horror":
        half = rng.uniform(24, 46)
        eye = f'<path d="M8 {y:.0f} Q100 {y - 2 * half:.0f} 192 {y:.0f} Q100 {y + 2 * half:.0f} 8 {y:.0f}Z" fill="{a}"/>'
        return (
            eye
            + _circle(100, y, half * 0.86, b)
            + f'<ellipse cx="100" cy="{y:.0f}" rx="4.5" ry="{half * 0.7:.0f}" fill="{paper}"/>'
        )
    if genre == "Romance":
        r, gap = rng.uniform(46, 60), rng.uniform(22, 36)
        return _circle(100 - gap, y, r, a) + _circle(
            100 + gap, y, r, b, 'style="mix-blend-mode:multiply"'
        )
    if genre == "Western":
        r = rng.uniform(56, 78)
        bands = "".join(
            _rect(0, 152 - i * 15, 200, 2 + i * 1.6, "#E9B872")
            for i in range(rng.randint(3, 5))
        )
        return _circle(x, 152, r, a) + bands + _rect(0, 152, 200, 60, b)
    if genre == "Film-Noir":
        slats = "".join(_rect(-60, 8 + i * 19, 320, 9, a) for i in range(10))
        return (
            _circle(x, y, 52, b)
            + f'<g transform="rotate({rng.choice((-24, -16, 16, 24))} 100 100)" opacity=".92">{slats}</g>'
        )
    if genre == "Action":
        n, turn = rng.randint(9, 15), rng.random()
        rays = "".join(
            _polygon(
                [
                    (x, y),
                    *(
                        (x + 260 * math.cos(t), y + 260 * math.sin(t))
                        for t in (
                            (i + turn) * 2 * math.pi / n,
                            (i + turn + 0.5) * 2 * math.pi / n,
                        )
                    ),
                ],
                a,
            )
            for i in range(n)
        )
        return rays + _circle(x, y, rng.uniform(22, 36), b)
    if genre == "Adventure":
        peaks = [
            (rng.uniform(-20, 60), rng.uniform(60, 100), b),
            (rng.uniform(70, 130), rng.uniform(30, 70), a),
        ]
        hills = "".join(
            _polygon([(px - 95, 200), (px, py), (px + 105, 200)], ink)
            for px, py, ink in peaks
        )
        return _circle(rng.uniform(40, 160), 48, 20, b) + hills
    if genre == "Comedy":
        arcs = "".join(
            f'<path d="M{20 + i * 54} 168 a27 {rng.uniform(40, 110):.0f} 0 0 1 54 0Z" fill="{ink}"/>'
            for i, ink in enumerate((a, b, a))
        )
        return arcs + _circle(47 + 54 * rng.randint(0, 2), 42, 15, a)
    if genre == "Drama":
        shift = rng.uniform(12, 40)
        return (
            f'<path d="M100 {y - 66:.0f} a66 66 0 0 0 0 132Z" fill="{a}"/>'
            f'<path d="M100 {y - 66 + shift:.0f} a66 66 0 0 1 0 132Z" fill="{b}"/>'
        )
    if genre == "Fantasy":
        stars = "".join(
            _circle(
                rng.uniform(12, 188), rng.uniform(12, 185), rng.uniform(1.6, 4.4), b
            )
            for _ in range(26)
        )
        return (
            stars
            + _circle(x, y, 52, a)
            + _circle(x + rng.choice((-24, 24)), y - 12, 45, paper)
        )
    if genre == "Mystery":
        return (
            _circle(x, y, 74, b)
            + _circle(x, y - 18, 25, paper)
            + _polygon(
                [(x - 9, y - 8), (x + 9, y - 8), (x + 24, y + 48), (x - 24, y + 48)],
                paper,
            )
            + _circle(rng.uniform(20, 180), 20, 9, a)
        )
    if genre == "Thriller":
        step = rng.choice((-1, 1)) * rng.uniform(6, 11)
        return "".join(
            _rect(
                100 - s,
                y - s,
                2 * s,
                2 * s,
                ink,
                f'transform="rotate({i * step:.0f} 100 {y:.0f})"',
            )
            for i, (s, ink) in enumerate(
                ((82, a), (66, paper), (51, a), (37, paper), (23, b))
            )
        )
    if genre == "War":
        top = rng.uniform(4, 24)
        return "".join(
            _polygon(
                [
                    (0, top + i * 38 + 44),
                    (100, top + i * 38),
                    (200, top + i * 38 + 44),
                    (200, top + i * 38 + 64),
                    (100, top + i * 38 + 20),
                    (0, top + i * 38 + 64),
                ],
                a if i % 2 else b,
            )
            for i in range(4)
        )
    if genre == "Musical":
        return "".join(
            _rect(14 + i * 22, 188 - h, 14, h, a if i % 2 else b, 'rx="7"')
            for i, h in enumerate(rng.uniform(34, 168) for _ in range(8))
        )
    if genre == "Children":
        cells = []
        for row in range(3):
            for column in range(3):
                left, top, ink = (
                    13 + column * 60,
                    10 + row * 60,
                    rng.choice((a, b, "#FFF6DE")),
                )
                cells.append(rng.choice((
                    _rect(left, top, 54, 54, ink),
                    _circle(left + 27, top + 27, 27, ink),
                    _polygon([(left, top + 54), (left + 27, top), (left + 54, top + 54)], ink),
                )))  # fmt: skip
        return "".join(cells)
    if genre == "Animation":
        trail = [
            (30 + i * 34, 150 - 105 * abs(math.sin((i + rng.random() * 0.3) * 1.05)))
            for i in range(5)
        ]
        return "".join(
            _circle(
                px,
                py,
                12 + i * 5,
                a if i == 4 else b,
                f'opacity="{0.35 + i * 0.16:.2f}"',
            )
            for i, (px, py) in enumerate(trail)
        )
    if genre == "Documentary":
        corners = "".join(
            f'<path d="M{cx} {cy + dy * 30} V{cy} H{cx + dx * 30}" fill="none" stroke="{a}" stroke-width="7"/>'
            for cx, cy, dx, dy in (
                (22, 22, 1, 1),
                (178, 22, -1, 1),
                (22, 182, 1, -1),
                (178, 182, -1, -1),
            )
        )
        return corners + _circle(x, y, rng.uniform(26, 42), b) + _circle(40, 42, 5, b)
    if genre == "Crime":
        if rng.random() < 0.5:  # behind bars, crossed out
            bars = "".join(_rect(8 + i * 28, 0, 13, 205, a) for i in range(7))
            left, tilt = rng.uniform(50, 130), rng.choice((-1, 1)) * rng.uniform(15, 50)
            slash = [
                (0, left + tilt),
                (200, left - tilt),
                (200, left - tilt + 34),
                (0, left + tilt + 34),
            ]
            return bars + _polygon(slash, b)
        holes = "".join(  # a target with a few shots in it
            _circle(rng.uniform(40, 160), rng.uniform(35, 165), 6, b)
            for _ in range(rng.randint(3, 6))
        )
        rings = "".join(
            _circle(100, 100, r, ink)
            for r, ink in ((82, a), (60, paper), (40, a), (18, paper))
        )
        return rings + holes
    beam = rng.uniform(40, 80)
    return _polygon(
        [(100 - 9, 0), (100 + 9, 0), (100 + beam, 178), (100 - beam, 178)], b
    ) + _rect(24, 178, 152, 9, a)


def poster_art(movie_id: int, genres) -> tuple[str, str]:
    """(CSS background-image value, title colour)."""
    genre = main_genre(genres)
    paper, a, b, title_ink = INKS.get(genre, DEFAULT_INKS)
    art = _motif(genre, a, b, paper, random.Random(int(movie_id)))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 300" preserveAspectRatio="xMidYMid slice">'
        f'<rect width="200" height="300" fill="{paper}"/>{art}'
        # keeps the title area clear whatever the motif does
        f'<rect y="{ART_HEIGHT}" width="200" height="{300 - ART_HEIGHT}" fill="{paper}"/></svg>'
    )
    return f"url('data:image/svg+xml,{quote(svg)}')", title_ink


def title_size(title: str) -> float:
    """Percent of the poster width. League Gothic is narrow, so even long titles stay readable."""
    longest_word = max(map(len, title.split()), default=1)
    by_length = next(
        (
            size
            for limit, size in ((9, 30), (16, 24), (28, 19), (44, 15))
            if len(title) <= limit
        ),
        12,
    )
    return min(by_length, 210 / longest_word)


def poster_html(
    movie_id: int, title: str, genres, year: str = "", image_url: str = ""
) -> str:
    """A TMDB image if there is one. The drawn poster stays underneath, so a dead link shows art, not a gap."""
    art, ink = poster_art(movie_id, genres)
    label = escape(f"{title} {year}".strip(), quote=True)
    if image_url:
        background = f"url('{escape(image_url, quote=True)}'), {art}"
        return f'<div class="mm-poster" role="img" aria-label="{label}" style="background-image:{background}"></div>'
    return (
        f'<div class="mm-poster" role="img" aria-label="{label}" style="background-image:{art};color:{ink}">'
        f'<span class="mm-poster-title" dir="ltr" style="font-size:{title_size(title):.1f}cqw">{escape(title)}</span></div>'
    )
