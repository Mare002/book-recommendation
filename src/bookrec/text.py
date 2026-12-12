"""Text repair and keys for book metadata."""

from __future__ import annotations

import html
import re
import unicodedata

# Source text was UTF-8 read as Latin-1 once or twice: "Ã?Â¼" / "Ã©" -> "ü" / "é".
_DOUBLE = re.compile(r"\xc3\?\xc2([\xa0-\xbf])")
_DOUBLE_LOST = re.compile(r"\xc3\?\xc2\?")
_LOST = re.compile(r"[\xc2\xc3]\?")
_SINGLE = re.compile(r"([\xc2-\xdf])([\x80-\xbf])")
UNRECOVERABLE = "\N{REPLACEMENT CHARACTER}"


def _single(m: re.Match) -> str:
    try:
        return (m.group(1) + m.group(2)).encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return m.group(0)


def fix_encoding(s: str) -> str:
    if not isinstance(s, str) or s.isascii():
        return s
    s = _DOUBLE.sub(lambda m: chr(ord(m.group(1)) + 0x40), s)
    s = _DOUBLE_LOST.sub(UNRECOVERABLE, s)
    s = _LOST.sub(UNRECOVERABLE, s)
    return _SINGLE.sub(_single, s)


def clean_text(s: str | None) -> str | None:
    if not isinstance(s, str):
        return None
    s = html.unescape(fix_encoding(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


_PARENS = re.compile(r"\([^()]*\)")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def fold_ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return s.encode("ascii", "ignore").decode("ascii").lower()


def title_key(title: str | None) -> str:
    """'The Fellowship of the Ring (Part 1)' -> 'the fellowship of the ring'"""
    if not isinstance(title, str) or not title:
        return ""
    t = title
    while True:
        stripped = _PARENS.sub(" ", t)
        if stripped == t:
            break
        t = stripped
    key = _NON_ALNUM.sub(" ", fold_ascii(t)).strip()
    if not key:
        key = _NON_ALNUM.sub(" ", fold_ascii(title)).strip()
    return key


def author_key(author: str | None) -> str:
    """'J. R. R. Tolkien', 'Tolkien J.R.R.', 'John Ronald Reuel Tolkien' -> 'tolkien'"""
    if not isinstance(author, str) or not author:
        return ""
    tokens = [t for t in _NON_ALNUM.split(fold_ascii(author)) if len(t) > 1]
    if not tokens:
        return _NON_ALNUM.sub("", fold_ascii(author))
    return tokens[-1]


def work_key(title: str | None, author: str | None) -> str:
    return f"{title_key(title)}|{author_key(author)}"


_ISBN_JUNK = re.compile(r"[^0-9A-Z]")


def normalize_isbn(isbn: str | None) -> str | None:
    if not isinstance(isbn, str):
        return None
    out = _ISBN_JUNK.sub("", isbn.upper())
    return out or None


def isbn10_valid(isbn: str | None) -> bool:
    if (
        not isbn
        or len(isbn) != 10
        or not isbn[:9].isdigit()
        or not (isbn[9].isdigit() or isbn[9] == "X")
    ):
        return False
    total = sum((10 - i) * int(c) for i, c in enumerate(isbn[:9]))
    total += 10 if isbn[9] == "X" else int(isbn[9])
    return total % 11 == 0
