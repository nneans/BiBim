"""Phrase extraction, second half: which clause of a unit carries an opinion. The classifier decides.

A unit with several clauses ('가격이 적당해서 | 항상 만족하고') may speak about an aspect in one clause only. For
each opinion the classifier found in the unit, every clause is classified alone, as if it were a whole review: KURE
reads the phrase without its surroundings, so the clause has to carry the opinion by itself. (Classified with the
review around it, a clause that says nothing passes too: '왔고' of '다 녹아서 왔고'.) A clause that alone gets
the same prediction (that aspect, the same polarity, not held) can stand for the unit; of several such clauses the
most confident one is taken. When no clause does, the opinion needs the clauses together ('덜 짰으면 | 좋았을듯')
and the unit stays whole.

Nothing is trained or set here: a clause is classified with the classifier's own calibration and hold threshold.

  pick(kiwi, loaded, items)   [(unit, {aspect: polarity})] -> [{aspect: phrase}]
  picker(kiwi, loaded)        the same as f(units, wanted), the form bibim.pipeline.analyze takes
"""
from . import classifier, clauses
from .labels import ASPECTS


def pick(kiwi, loaded, items, hold=None, batch_size=64):
    """loaded = classifier.load(model, device). hold: instead of the classifier's own hold threshold."""
    model, tok, meta = loaded
    out, rows, owner = [], [], []
    for i, (unit, opinions) in enumerate(items):
        whole = clauses.clean(kiwi, unit) or unit.strip()
        out.append({a: whole for a in opinions})
        for written, phrase in clauses.clause_candidates(kiwi, unit) if opinions else []:
            rows.append({"unit": written, "review": written})
            owner.append((i, phrase))
    if not rows:
        return out
    hold = classifier.decide_config(meta, hold)["hold"]
    logits, _ = classifier.logits(model, tok, rows, batch_size, meta["config"]["model"]["max_len"])
    conf, arg = classifier.top_class(logits, meta["calibration"])                                        # (clauses, aspects)
    best = {}
    for k, (i, phrase) in enumerate(owner):
        for a, polarity in items[i][1].items():
            j = ASPECTS.index(a)
            c = float(conf[k, j])
            if classifier.CLASSES[int(arg[k, j])] == polarity and c >= hold and c > best.get((i, a), (0.0, None))[0]:
                best[(i, a)] = (c, phrase)
    for (i, a), (_, phrase) in best.items():
        out[i][a] = phrase
    return out


def picker(kiwi, loaded, hold=None):
    """-> f(classified units, wanted aspects per unit) -> [{aspect: phrase}]"""
    return lambda units, wanted: pick(
        kiwi, loaded, [(u["unit"], {a: u["opinions"][a] for a in w}) for u, w in zip(units, wanted)], hold)
