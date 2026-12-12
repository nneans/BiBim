"""Where a review is cut: at sentence ends, and once more after contrast/listing connective endings.
Rules only, no training. bibim.segment joins some of these pieces back and never adds a cut.

  pieces(kiwi, text, clauses=True)     -> [(start, end, cut)] the pieces and the cut that starts each
  base_units(kiwi, text, clauses=True) -> [(start, end)] the pieces, a predicate-less start joined to the one after it
  blocks(kiwi, text)                   -> the text split at line breaks that end a sentence
  is_clause_end(toks, i, endings)      -> does token i end a clause with one of `endings`
  join_dangling(kiwi, text, spans)     -> spans with a predicate-less start joined to the piece after it
"""
import re

# Kiwi returns the final-consonant jamo U+11AB ('ᆫ데'), not the compatibility jamo 'ㄴ' (U+3134): both are listed.
CLAUSE_EC = {'는데', '은데', 'ㄴ데', 'ᆫ데', '던데', '지만', '고', '면서', '으면서'}
# Kiwi sometimes reads '맛있는데' as ETM '는' + NNB '데' instead of EC '는데'. Treat it as the connective when
# '데' is glued to the ending and not followed by a particle or copula ('먹는 데에', '하는 데이다' stay whole).
NOUN_DE_ETM = {'는', '은', 'ㄴ', 'ᆫ', '던'}


def is_clause_end(toks, i, endings):
    tok = toks[i]
    nxt = toks[i + 1] if i + 1 < len(toks) else None
    if tok.tag == 'EC' and tok.form in endings:
        # '먹고 있어요', '사고 싶어요' (auxiliary verb) and '말고는', '먹고도' (particle) are one clause, not two;
        # cutting them would leave fragments like '있습니다.'.
        return not (nxt and (nxt.tag.startswith('VX') or nxt.tag.startswith('J')))
    if tok.tag != 'NNB' or tok.form != '데' or i == 0:
        return False
    prev = toks[i - 1]
    return (prev.tag == 'ETM' and prev.form in NOUN_DE_ETM and prev.start + prev.len == tok.start
            and not (nxt and (nxt.tag.startswith('J') or nxt.tag == 'VCP')))


# Line breaks: Kiwi reads them as spaces, so '괜츈해요\n많이 파세요' would be one unit.
# A break ends a sentence when the line ends in a sentence ending or in punctuation/emoticon/emoji; a break
# after a connective, adverb or noun ('떼어내느라\n고생했어요', '제일\n큰대자') is a wrapped line. Trailing '~~'
# and a playful final consonant ('맛있어용') are looked through.
LINE_END_TAGS = {'EF', 'SF', 'SE', 'SW', 'W_EMOJI'}
LINE_SKIP_TAGS = {'SO', 'Z_CODA'}


def is_line_end(kiwi, line):
    for tok in reversed(kiwi.tokenize(line)):
        if tok.tag not in LINE_SKIP_TAGS:
            return tok.tag in LINE_END_TAGS
    return False


def blocks(kiwi, text):
    """(start, end) pieces of text between line breaks that end a sentence; text without breaks is one piece."""
    out, start, line = [], 0, 0
    for m in re.finditer('\n', text):
        if is_line_end(kiwi, text[line:m.start()]):
            out.append((start, m.start()))
            start = m.end()
        line = m.end()
    return out + [(start, len(text))]


def pieces(kiwi, text, clauses=True):
    """[(start, end, cut)]: the pieces of text and the cut that starts each - 'line' (the first piece of a block
    between sentence-ending line breaks), 'sent' (a sentence end) or 'clause:<ending>'.
    clauses=False cuts at sentence ends only."""
    out = []
    for base, block_end in blocks(kiwi, text):
        first = True
        for sent in kiwi.split_into_sents(text[base:block_end]):
            cuts = [(base + sent.start, 'line' if first else 'sent')]
            first = False
            toks = kiwi.tokenize(sent.text) if clauses else []
            for i, tok in enumerate(toks):
                end = base + sent.start + tok.start + tok.len
                if is_clause_end(toks, i, CLAUSE_EC) and end < base + sent.end:
                    cuts.append((end, 'clause:' + tok.form))
            cuts.append((base + sent.end, None))
            for (s, cut), (e, _) in zip(cuts, cuts[1:]):
                while s < e and text[s].isspace():
                    s += 1
                while e > s and text[e - 1].isspace():
                    e -= 1
                if e > s:
                    out.append((s, e, cut))
    return out


def base_units(kiwi, text, clauses=True):
    """[(start, end)] of the pieces. Cut at clauses, a piece that cannot stand alone is joined forward (join_dangling)."""
    spans = [(s, e) for s, e, _ in pieces(kiwi, text, clauses)]
    return join_dangling(kiwi, text, spans) if clauses else spans


PREDICATE_TAGS = ('VV', 'VA', 'VX', 'VCP', 'VCN', 'XR', 'EF', 'EC', 'ETM', 'ETN', 'MAG', 'IC')


def dangling(kiwi, piece):
    """A piece with no predicate that stops on a particle ('옆지느러미가.', '맛이.', '가성비도.', '여름엔') is the
    start of the next unit, cut off by a stray full stop. Short verdicts with no particle ('굿', '추천') are kept."""
    toks = [t for t in kiwi.tokenize(piece) if not t.tag.startswith('S')]
    return bool(toks) and toks[-1].tag.startswith('J') and not any(t.tag.startswith(PREDICATE_TAGS) for t in toks)


def join_dangling(kiwi, text, spans):
    out = []
    for s, e in spans:
        if out and out[-1][2]:  # previous piece was dangling: this one completes it
            s = out.pop()[0]
        out.append((s, e, dangling(kiwi, text[s:e])))
    return [(s, e) for s, e, _ in out]
