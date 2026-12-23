import re
import string

import pytest
from babel import Locale

from src.data import PROJECT_ROOT
from src.i18n import translator
from src.i18n.translator import LANGUAGES, Translator, is_rtl, load_messages

ENGLISH = load_messages("en")


def _fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def _texts(message) -> list[str]:
    return list(message.values()) if isinstance(message, dict) else [message]


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_language_has_exactly_the_english_keys(language):
    assert load_messages(language).keys() == ENGLISH.keys()


@pytest.mark.parametrize("language", LANGUAGES)
def test_translations_use_the_same_placeholders(language):
    for key, message in load_messages(language).items():
        expected = set().union(*map(_fields, _texts(ENGLISH[key])))
        for text in _texts(message):
            assert text.strip(), f"{language} {key} is empty"
            # a plural form may leave out the number ("one film"), nothing may invent a placeholder
            missing_allowed = {"shown"} if isinstance(message, dict) else set()
            assert _fields(text) <= expected, f"{language} {key}"
            assert expected - _fields(text) <= missing_allowed, f"{language} {key}"


@pytest.mark.parametrize("language", LANGUAGES)
def test_plurals_cover_every_form_of_the_language(language):
    forms = set(Locale.parse(language).plural_form.tags) | {"other"}
    for key, message in load_messages(language).items():
        assert isinstance(message, dict) == isinstance(ENGLISH[key], dict), key
        if isinstance(message, dict):
            assert set(message) == forms, f"{language} {key}"


def test_every_key_used_in_the_app_exists():
    sources = "\n".join(
        p.read_text(encoding="utf-8") for p in (PROJECT_ROOT / "app").rglob("*.py")
    )
    used = set(
        re.findall(
            r"""\bt(?:ranslator\(\))?\(\s*["']([a-z_]+\.[A-Za-z_.]+)["']""", sources
        )
    )
    assert len(used) > 80
    assert used <= ENGLISH.keys()


def test_arabic_plurals():
    t = Translator("ar")
    found = [t("discover.found", count=n, shown=str(n)) for n in (0, 1, 2, 3, 11, 100)]
    assert found == [
        "لا توجد أفلام",
        "فيلم واحد",
        "فيلمان",
        "3 أفلام",
        "11 فيلمًا",
        "100 فيلم",
    ]


def test_latin_names_are_isolated_in_arabic_only():
    title = "Star Wars: Episode VI"
    assert f"\u2068{title}\u2069" in Translator("ar")("home.next_film", title=title)
    assert Translator("en")("home.next_film", title=title) == f"Watch {title} next"
    t = Translator("ar")
    assert t.isolate(t.isolate(title)) == t.isolate(title)
    assert t.isolate("5") == "5"


def test_missing_text_falls_back_to_english_then_to_the_key(monkeypatch):
    real = load_messages

    def with_a_gap(language):
        messages = dict(real(language))
        if language == "fr":
            del messages["nav.home"]
        return messages

    monkeypatch.setattr(translator, "load_messages", with_a_gap)
    t = Translator("fr")
    assert t("nav.home") == "Home"
    assert t("nav.discover") == "Découvrir"
    assert t("no.such.key") == "no.such.key"


def test_unknown_language_becomes_english():
    assert Translator("xx").language == "en"


def test_only_arabic_is_right_to_left():
    assert [language for language in LANGUAGES if is_rtl(language)] == ["ar"]
