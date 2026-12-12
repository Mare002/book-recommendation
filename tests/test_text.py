import math

import pytest

from bookrec.text import (
    UNRECOVERABLE,
    author_key,
    clean_text,
    fix_encoding,
    isbn10_valid,
    normalize_isbn,
    title_key,
    work_key,
)


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("Der KÃ?Â¶nig in Gelb.", "Der König in Gelb."),  # double-encoded, lost byte
        ("ErzÃ?Â¤hlungen", "Erzählungen"),
        ("Le ClÃ?Â©zio", "Le Clézio"),
        ("ColecciÃ³ ClÃ ssica", "Colecció Clàssica"),  # single-encoded
        ("BiografÃ­as", "Biografías"),
        ("plain ascii", "plain ascii"),
        ("Already fine: Müller", "Already fine: Müller"),
    ],
)
def test_fix_encoding(raw, fixed):
    assert fix_encoding(raw) == fixed


def test_fix_encoding_marks_lost_characters():
    assert fix_encoding("Ulysses (Ã?Â?bersetzg.)") == f"Ulysses ({UNRECOVERABLE}bersetzg.)"
    assert fix_encoding("Las cenizas de Ã?ngela") == f"Las cenizas de {UNRECOVERABLE}ngela"


def test_clean_text():
    assert clean_text("  Tom &amp; Jerry \n ") == "Tom & Jerry"
    assert clean_text("   ") is None
    assert clean_text(None) is None
    assert clean_text(math.nan) is None  # pandas missing value


@pytest.mark.parametrize(
    "title",
    [
        "The Fellowship of the Ring (The Lord of the Rings, Part 1)",
        "The Fellowship of the Ring (Lord of the Rings (Paperback))",
        "The Fellowship of the Ring",
        "THE FELLOWSHIP OF THE RING!",
    ],
)
def test_title_key_groups_editions(title):
    assert title_key(title) == "the fellowship of the ring"


def test_title_key_keeps_title_that_is_only_parentheses():
    assert title_key("(Paperback)") == "paperback"


@pytest.mark.parametrize(
    "author",
    [
        "J. R. R. Tolkien",
        "J.R.R. TOLKIEN",
        "John Ronald Reuel Tolkien",
        "Tolkien J.R.R.",
        "Tolkien",
    ],
)
def test_author_key_variants(author):
    assert author_key(author) == "tolkien"


def test_work_key_separates_same_title_different_author():
    assert work_key("Selected Poems", "Robert Frost") != work_key(
        "Selected Poems", "Emily Dickinson"
    )


def test_work_key_missing_values():
    assert work_key(None, math.nan) == "|"


def test_normalize_isbn():
    assert normalize_isbn("0-345-33968-x") == "034533968X"
    assert normalize_isbn("0*553*072412") == "0553072412"
    assert normalize_isbn("B00009ANY9") == "B00009ANY9"
    assert normalize_isbn("") is None
    assert normalize_isbn(math.nan) is None


def test_isbn10_valid():
    assert isbn10_valid("0345339681")  # The Hobbit
    assert isbn10_valid("034533968X") is False
    assert isbn10_valid("B00009ANY9") is False  # ASIN, kept but flagged
    assert isbn10_valid(None) is False
