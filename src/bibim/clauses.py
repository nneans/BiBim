"""Phrase extraction: the core phrase of a unit, which is what KURE embeds.

A unit still carries words that say nothing about the reason: intensifiers ('너무', '진짜'), connectives
('그리고'), interjections, punctuation and emoticons. And a unit may hold two clauses ('싱싱해서 | 바로 요리
합니다'). This module only removes and cuts; it never rewrites, so every phrase is original wording.

  clean(kiwi, text)             the text without the droppable words
  clauses(kiwi, unit)           clause spans of the unit, cut after connective endings
  clause_candidates(kiwi, unit) the clauses a phrase may be taken from: (as written, cleaned)
  candidates(kiwi, unit)        cleaned whole unit first, then each cleaned clause (deduplicated)

Which candidate stands for which opinion is decided later, by the classifier (see phrases.pick). A unit with nothing
left after cleaning falls back to the unit itself.
"""
import re

from . import paths
from .segment_rules import is_clause_end
from .files import load_yaml

_CFG = load_yaml(paths.CLAUSES_CONFIG)
DROP_ADVERBS = set(_CFG["drop_adverbs"])
DROP_INTERJECTIONS = set(_CFG["drop_interjections"])
DROP_WORD_TAGS = tuple(_CFG["drop_word_tags"])
DROP_EDGE_TAGS = tuple(_CFG["drop_edge_tags"])
CLAUSE_ENDINGS = set(_CFG["clause_endings"])
MIN_CLAUSE = _CFG["min_clause_chars"]
_EDGE = re.compile(r"^[\s,.~!?…·\-]+|[\s,.~!?…·\-]+$")


def _is_edge(tok):
    return tok.tag.startswith(DROP_EDGE_TAGS)


def _is_filler(tok):
    """A connective, or a listed intensifier or interjection. Unlisted ones stay: they may carry the meaning."""
    return (tok.tag.startswith(DROP_WORD_TAGS) or (tok.tag == "MAG" and tok.form in DROP_ADVERBS)
            or (tok.tag == "IC" and tok.form in DROP_INTERJECTIONS))


def clean(kiwi, text):
    """text without droppable words; original characters only. '' if nothing is left.

    Works per space-separated word so a typo is never cut open ('좋ㅇ아요' stays whole): punctuation and emoticons
    are peeled from the two ends of a word, and a filler is dropped only when it is the whole remaining word."""
    toks = kiwi.tokenize(text)
    words = []
    for m in re.finditer(r"\S+", text):
        inside = [t for t in toks if m.start() <= t.start < m.end()]
        while inside and _is_edge(inside[0]):
            inside.pop(0)
        while inside and _is_edge(inside[-1]):
            inside.pop()
        if not inside or all(_is_filler(t) for t in inside):
            continue
        words.append(text[inside[0].start:min(m.end(), inside[-1].start + inside[-1].len)])
    return _EDGE.sub("", " ".join(words))


def clauses(kiwi, unit):
    """[(start, end)] clauses of the unit. One clause = the unit itself."""
    toks = kiwi.tokenize(unit)
    cuts = [0]
    for i, tok in enumerate(toks):
        end = tok.start + tok.len
        if end < len(unit) and is_clause_end(toks, i, CLAUSE_ENDINGS) and unit[end:].strip():
            cuts.append(end)
    cuts.append(len(unit))
    return [(s, e) for s, e in zip(cuts, cuts[1:]) if unit[s:e].strip()]


def clause_candidates(kiwi, unit):
    """[(the clause as written, its cleaned phrase)] of a unit with more than one clause; [] for a one-clause unit.
    A clause too short after cleaning, or the same as the whole unit or an earlier clause, is left out."""
    spans = clauses(kiwi, unit)
    if len(spans) < 2:
        return []
    seen, out = {clean(kiwi, unit) or unit.strip()}, []
    for s, e in spans:
        phrase = clean(kiwi, unit[s:e])
        if len(phrase.replace(" ", "")) >= MIN_CLAUSE and phrase not in seen:
            seen.add(phrase)
            out.append((unit[s:e].strip(), phrase))
    return out


def candidates(kiwi, unit):
    """Cleaned phrases the unit offers: the whole unit first, then its clauses. Never empty."""
    return [clean(kiwi, unit) or unit.strip()] + [phrase for _, phrase in clause_candidates(kiwi, unit)]
