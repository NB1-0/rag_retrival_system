from __future__ import annotations

from dataclasses import dataclass
import html
from html.parser import HTMLParser
import re
from typing import List, Tuple


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
    "you",
    "your",
}


PUNCT_RE = re.compile(r"[^\w\s]")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


@dataclass(frozen=True)
class PreprocessOptions:
    lowercase: bool = True
    remove_html: bool = True
    remove_punct: bool = True
    tokenize: bool = True
    remove_stopwords: bool = True
    stemming: bool = False
    lemmatize: bool = False


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: List[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self._chunks.append(data)

    def get_data(self) -> str:
        return " ".join(self._chunks)


def strip_html(text: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(text)
    stripper.close()
    return html.unescape(stripper.get_data())


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def _cons(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _cons(word, i - 1)
    return True


def _measure(word: str) -> int:
    n = 0
    i = 0
    length = len(word)
    while True:
        if i >= length:
            return n
        if not _cons(word, i):
            break
        i += 1
    i += 1
    while True:
        while True:
            if i >= length:
                return n
            if _cons(word, i):
                break
            i += 1
        i += 1
        n += 1
        while True:
            if i >= length:
                return n
            if not _cons(word, i):
                break
            i += 1
        i += 1


def _vowel_in_stem(word: str) -> bool:
    return any(not _cons(word, i) for i in range(len(word)))


def _double_consonant(word: str) -> bool:
    if len(word) < 2:
        return False
    return word[-1] == word[-2] and _cons(word, len(word) - 1)


def _cvc(word: str) -> bool:
    if len(word) < 3:
        return False
    if not _cons(word, -1) or _cons(word, -2) or not _cons(word, -3):
        return False
    return word[-1] not in "wxy"


def porter_stem(word: str) -> str:
    if len(word) <= 2:
        return word

    w = word
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]

    if w.endswith("eed"):
        stem = w[:-3]
        if _measure(stem) > 0:
            w = w[:-1]
    elif w.endswith("ed"):
        stem = w[:-2]
        if _vowel_in_stem(stem):
            w = stem
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif _double_consonant(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif _measure(w) == 1 and _cvc(w):
                w += "e"
    elif w.endswith("ing"):
        stem = w[:-3]
        if _vowel_in_stem(stem):
            w = stem
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif _double_consonant(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif _measure(w) == 1 and _cvc(w):
                w += "e"

    if w.endswith("y"):
        stem = w[:-1]
        if _vowel_in_stem(stem):
            w = stem + "i"

    for suffix, replacement, min_measure in [
        ("ational", "ate", 1),
        ("tional", "tion", 1),
        ("enci", "ence", 1),
        ("anci", "ance", 1),
        ("izer", "ize", 1),
        ("bli", "ble", 1),
        ("alli", "al", 1),
        ("entli", "ent", 1),
        ("eli", "e", 1),
        ("ousli", "ous", 1),
        ("ization", "ize", 1),
        ("ation", "ate", 1),
        ("ator", "ate", 1),
        ("alism", "al", 1),
        ("iveness", "ive", 1),
        ("fulness", "ful", 1),
        ("ousness", "ous", 1),
        ("aliti", "al", 1),
        ("iviti", "ive", 1),
        ("biliti", "ble", 1),
    ]:
        if w.endswith(suffix):
            stem = w[: -len(suffix)]
            if _measure(stem) >= min_measure:
                w = stem + replacement
            break

    for suffix, replacement, min_measure in [
        ("icate", "ic", 1),
        ("ative", "", 1),
        ("alize", "al", 1),
        ("iciti", "ic", 1),
        ("ical", "ic", 1),
        ("ful", "", 1),
        ("ness", "", 1),
    ]:
        if w.endswith(suffix):
            stem = w[: -len(suffix)]
            if _measure(stem) >= min_measure:
                w = stem + replacement
            break

    for suffix in [
        "al",
        "ance",
        "ence",
        "er",
        "ic",
        "able",
        "ible",
        "ant",
        "ement",
        "ment",
        "ent",
        "ion",
        "ou",
        "ism",
        "ate",
        "iti",
        "ous",
        "ive",
        "ize",
    ]:
        if w.endswith(suffix):
            stem = w[: -len(suffix)]
            if suffix == "ion":
                if stem and stem[-1] not in "st":
                    break
            if _measure(stem) > 1:
                w = stem
            break

    if w.endswith("e"):
        stem = w[:-1]
        if _measure(stem) > 1 or (_measure(stem) == 1 and not _cvc(stem)):
            w = stem
    if _measure(w) > 1 and _double_consonant(w) and w.endswith("l"):
        w = w[:-1]
    return w


IRREGULAR_LEMMA = {
    "children": "child",
    "mice": "mouse",
    "geese": "goose",
    "men": "man",
    "women": "woman",
    "teeth": "tooth",
    "feet": "foot",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "went": "go",
    "gone": "go",
}


def simple_lemmatize(token: str) -> str:
    if token in IRREGULAR_LEMMA:
        return IRREGULAR_LEMMA[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    return token


def preprocess_text(text: str, options: PreprocessOptions) -> Tuple[str, List[str]]:
    trace: List[str] = []
    working = text

    if options.remove_html:
        working = strip_html(working)
        trace.append("Remove HTML")

    if options.lowercase:
        working = working.lower()
        trace.append("Lowercase")

    if options.remove_punct:
        working = PUNCT_RE.sub(" ", working)
        trace.append("Remove punctuation")

    tokens: List[str] = []
    if options.tokenize:
        tokens = tokenize(working)
        trace.append("Tokenize")
    else:
        working = normalize_whitespace(working)

    if tokens:
        if options.remove_stopwords:
            tokens = [t for t in tokens if t not in STOP_WORDS]
            trace.append("Remove stop words")
        if options.stemming:
            tokens = [porter_stem(t) for t in tokens]
            trace.append("Stem")
        if options.lemmatize:
            tokens = [simple_lemmatize(t) for t in tokens]
            trace.append("Lemmatize")
        working = " ".join(tokens)

    working = normalize_whitespace(working)
    return working, trace
