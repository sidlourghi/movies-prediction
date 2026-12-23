"""Interface texts. One JSON file per language in locales/, all with the same keys as en.json."""

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from babel import Locale

logger = logging.getLogger(__name__)

LOCALES_DIR = Path(__file__).parent / "locales"
DEFAULT_LANGUAGE = "en"
# code -> name in the language itself, so people can find theirs whatever the interface is set to
LANGUAGES = {
    "en": "English",
    "ar": "العربية",
    "fr": "Français",
    "es": "Español",
    "it": "Italiano",
    "de": "Deutsch",
}


@lru_cache(maxsize=16)
def load_messages(language: str) -> dict:
    return json.loads((LOCALES_DIR / f"{language}.json").read_text(encoding="utf-8"))


def is_rtl(language: str) -> bool:
    return Locale.parse(language).character_order == "right-to-left"


class Translator:
    """t("home.title") or t("discover.found", count=3, shown="3").

    A message can be a dict of plural forms. The form is chosen by the language's own CLDR rule: English
    has two, Arabic six. A text missing in one language falls back to English, then to the key itself, so
    a gap in a translation is visible but never an error.
    """

    def __init__(self, language: str):
        self.language = language if language in LANGUAGES else DEFAULT_LANGUAGE

    def isolate(self, text: str) -> str:
        """Latin words inside Arabic text, marked with Unicode isolates (FSI, PDI).

        Without them the browser reorders the punctuation of "Star Wars: Episode VI" with the sentence.
        """
        if (
            is_rtl(self.language)
            and re.search("[A-Za-z]", text)
            and "\u2068" not in text
        ):
            return f"\u2068{text}\u2069"
        return text

    def __call__(self, key: str, count: int | None = None, **values) -> str:
        values = {
            name: self.isolate(value) if isinstance(value, str) else value
            for name, value in values.items()
        }
        for language in (self.language, DEFAULT_LANGUAGE):
            message = load_messages(language).get(key)
            if isinstance(message, dict):
                form = Locale.parse(language).plural_form(count or 0)
                message = message.get(form, message.get("other"))
            if message is not None:
                return message.format(count=count, **values)
            logger.warning("no %s text for %r", language, key)
        return key
