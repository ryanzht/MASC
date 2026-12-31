"""Shared English spaCy segmentation for source, rewrite and receiver."""

import itertools
import re
from functools import lru_cache

import numpy as np
import spacy
from spacy.attrs import SENT_START
from spacy.language import Language

END = re.compile(r"""([.!?]+)(["'’”»)\]]*)$""")
WORD = re.compile(r"\S+")
PREFIX = re.compile(
    r"(?i)\b(?:mr|mrs|(?-i:Ms|ms)|dr|prof|st|eqs?|e\.g|i\.e|cf|vs|approx|refs|sec|no|pp?|ca)\.$"
)
STARTER = re.compile(
    r"(?:I|We|You|They|He|She|It|This|That|These|Those|After|Before|Since|Then|The|Indeed|However|Another|Most|In|On|A|An|Each|For|But|As|By|At|When|While|There|From|During|Next)\b"
)


def _break(left, right):
    match = END.search(left)
    if not match:
        return False
    mark, closer = match.groups()
    # An initial or abbreviation does not always end a sentence.
    if mark == ".":
        if re.search(r"\bet al\.$", left, re.IGNORECASE):
            return right[:1].isupper() or right.startswith(("“", '"'))
        if PREFIX.search(left) or (
            re.search(r"(?i)\b(?:figs?|ref)\.$", left) and right[:1].isdigit()
        ):
            return False
        if re.search(r"\b[cdr]\.$", left) and right[:1].isdigit():
            return False
        if (
            re.search(r"\b(?:etc|jr|sr|inc|ltd)\.[)]?$", left, re.IGNORECASE)
            and right[:1].islower()
        ):
            return False
        if re.search(r"(?<![\w&°'’])(?:[A-Za-z]\.)+$", left):
            if re.search(
                r"\b(?:Section|Appendix|Phase|Table|Figure|Part|Fase) (?:[IVX]+-)?[A-Z]\.$",
                left,
            ):
                return True
            if re.search(r"\b(?:for|in|using|with) [RC]\.$", left) and right[0].isupper():
                return True
            if re.search(r"\b[A-Z],? (?:and|or) [A-Z]\.$", left):
                return True
            if right.startswith("§"):
                return False
            return bool(
                STARTER.match(right)
                or re.search(r"\b(?:[A-Z]\.){3,}$", left)
                and right[:1].isupper()
            )
    if mark.startswith("...") and right[:1].islower():
        return False
    if mark in ("?", "!"):
        if right[:1].islower() and (closer or right.startswith(("on page ", "on p. ", "had "))):
            return False
        # Multiple inline questions introduced by a colon form one quoted list.
        if closer and right.startswith(("“", '"')) and re.search(r':\s*["“]', left):
            return False
    return True


@Language.component("masc_sentence_boundaries")
def _boundaries(doc):
    """Set Doc.sents on the raw text without consulting stored offsets or IDs."""
    if not len(doc):
        return doc
    starts = np.full(len(doc), -1, dtype=np.int64)
    starts[0] = 1
    text = doc.text
    words = list(WORD.finditer(text))
    tokens = {tok.idx: tok.i for tok in doc if not tok.is_space}
    start = 0
    for w, nxt in itertools.pairwise(words):
        if not END.search(w.group()):
            continue
        left = text[start : w.end()]
        right = text[nxt.start() : nxt.start() + 60]
        if _break(left, right):
            starts[tokens[nxt.start()]] = 1
            start = nxt.start()
    return doc.from_array([SENT_START], starts.view(np.uint64))


@lru_cache(maxsize=1)
def pipeline():
    # No dependency parser after this component can override sentence starts.
    nlp = spacy.blank("en")
    nlp.add_pipe("masc_sentence_boundaries")
    return nlp


def sentence_spans(text):
    if not text.strip():
        return []
    spans = []
    for span in pipeline()(text).sents:
        if span.text.strip():
            spans.append(
                (
                    span.start_char + len(span.text) - len(span.text.lstrip()),
                    span.end_char - len(span.text) + len(span.text.rstrip()),
                )
            )
    return spans


def split_sentences(text):
    return [text[a:b] for a, b in sentence_spans(text)]


def is_single_complete_sentence(text):
    return bool(END.search(text.strip()) and split_sentences(text) == [text.strip()])


def check_document(text, expected):
    """An equal count alone cannot rule out a lost and an inserted boundary."""
    actual = split_sentences(text)
    if actual != list(expected):
        raise ValueError(f"sentence alignment mismatch: {len(actual)} vs {len(expected)}")
    if not all(END.search(s) for s in actual) or not actual:
        raise ValueError("empty or incomplete document")


def assemble(text, spans, replacements):
    """Keep all original whitespace between spans, including CRLF and blank lines."""
    parts = []
    cursor = 0
    for (start, end), sentence in zip(spans, replacements, strict=True):
        parts.extend((text[cursor:start], sentence))
        cursor = end
    parts.append(text[cursor:])
    result = "".join(parts)
    check_document(result, replacements)
    check_document(" ".join(replacements), replacements)
    return result
