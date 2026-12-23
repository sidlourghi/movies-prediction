"""Text folding for search: case and accents never get in the way of finding something."""

import unicodedata


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return without_accents.replace("’", "'")
