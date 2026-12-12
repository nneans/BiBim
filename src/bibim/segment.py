"""Segmentation: cut a review into units.

segment_rules.py cuts at sentence ends and after contrast/listing connectives (segment_rules.pieces). That keeps one unit
from holding two opposite verdicts on the same aspect, but a few shapes of piece cannot stand alone. This module
joins those back and never adds a cut:

  back    a vague verdict after a connective         '배송 빠르고 | 좋아요'
  back    a short buy/eat piece after '고'           '믿고 | 구매 하세요'   (not repurchase: '또 살게요')
  back    punctuation or emoticons only              '싸고 | .'
  back    a sentence end inside a word               '많네 | 료 ㅜㅜ'
  forward a lead-in with no predicate                '정말... | 맛이 없습니다', '배송. | 빠르구요'

Word lists live in configs/segment.yaml.
"""
from . import paths
from .segment_rules import join_dangling, pieces
from .files import load_yaml

_CFG = load_yaml(paths.SEGMENT_CONFIG)
GENERIC = set(_CFG["generic_verdicts"])
VERDICT_NOUNS = GENERIC | set(_CFG["verdict_nouns"])
ACTION = set(_CFG["action_verbs"])
REPEAT = set(_CFG["repeat_markers"])
ACTION_MAX = _CFG["action_max_chars"]
LEAD_NOUN_MAX = _CFG["lead_in_noun_max_chars"]

PREDICATE = ("VV", "VA", "VX", "VCP", "VCN", "XR", "XSV", "XSA", "EF", "EC", "ETM", "ETN")
FUNCTION = ("S", "E", "J", "X", "MAG", "MAJ", "IC", "VX", "VCP", "Z", "W_")   # carries no verdict of its own


def _content(kiwi, piece):
    return [t for t in kiwi.tokenize(piece) if not t.tag.startswith(("S", "W_", "Z"))]


def is_empty(kiwi, piece):
    """'.', 'ㅜㅜ', '😊': nothing but punctuation, emoticons, emoji."""
    return not _content(kiwi, piece)


def is_generic_verdict(kiwi, piece):
    """'좋아요 ㅎ', '너무 좋습니다!!', '별로에요': every content morpheme is a verdict word that names no aspect.
    '맛있어요', '빨라요' name one, so they stay their own unit."""
    content = [t.form for t in kiwi.tokenize(piece) if t.form in GENERIC or not t.tag.startswith(FUNCTION)]
    return bool(content) and all(f in GENERIC for f in content)


def is_action_after_go(kiwi, piece):
    """'구매 하세요', '먹어야해요': a short piece led by a buy/eat verb continues the '고' clause before it."""
    toks = _content(kiwi, piece)
    if len(piece.strip()) > ACTION_MAX or any(t.form in REPEAT for t in toks):
        return False
    lead = [t for t in toks if not t.tag.startswith(("MAG", "XPN", "MM"))]
    return bool(lead) and lead[0].form in ACTION


def is_glued(text, start):
    """A sentence cut between two Hangul syllables with nothing in between: Kiwi ended a sentence inside a word."""
    return start > 0 and all("가" <= ch <= "힣" for ch in text[start - 1:start + 1])


def is_lead_in(kiwi, piece):
    """'정말...', '음...', '배송.', '꼬막.': only adverbs/interjections, or one short noun - the start of the next
    piece. Longer noun sentences ('사이즈 중급이하.', '전부다쓰레기.') are verdicts and stay."""
    toks = [t for t in _content(kiwi, piece) if not t.tag.startswith("J")]
    if not toks or any(t.tag.startswith(PREDICATE) or t.form in VERDICT_NOUNS for t in toks):
        return False
    if all(t.tag in ("MAG", "MAJ", "IC", "MM") for t in toks):
        return True
    return len(toks) == 1 and toks[0].tag in ("NNG", "NNP") and len(toks[0].form) <= LEAD_NOUN_MAX


def split(kiwi, text):
    """[(start, end)] units of text."""
    joined = []                                   # [start, end, cut]
    for s, e, cut in pieces(kiwi, text):
        piece = text[s:e]
        back = joined and cut != "line" and (
            is_empty(kiwi, piece)
            or (cut == "sent" and is_glued(text, s))
            or (cut.startswith("clause:") and is_generic_verdict(kiwi, piece))
            or (cut == "clause:고" and is_action_after_go(kiwi, piece)))
        if back:
            joined[-1][1] = e
        else:
            joined.append([s, e, cut])
    out = []                                      # [start, end, is lead-in]; lead-ins never cross a 'line' cut
    for s, e, cut in joined:
        if out and out[-1][2] and cut != "line":
            out[-1][1] = e
            out[-1][2] = is_lead_in(kiwi, text[out[-1][0]:e])
        else:
            out.append([s, e, is_lead_in(kiwi, text[s:e])])
    return join_dangling(kiwi, text, [(s, e) for s, e, _ in out])
