"""Annotation items (schema 2.1.0): the format rules the silver and test-sheet validators share, and the one
summary label of a unit."""
from .labels import ASPECTS, KINDS, POLARITIES, TARGETS


def item_errors(item, evidence_text, condition_text=None):
    """Problems of one item. The evidence must be a verbatim piece of `evidence_text`; a condition, when given,
    of `condition_text` (default: the same text)."""
    errs, ev = [], item.get("evidence", "")
    if not ev or ev not in evidence_text:
        errs.append(f"evidence not in text: {ev!r}")
    elif item.get("occurrence", 1) > evidence_text.count(ev):
        errs.append(f"occurrence too large: {ev!r}")
    kind = item.get("kind")
    if kind not in KINDS:
        return errs + [f"bad kind {kind}"]
    if kind == "opinion":
        for field, allowed in (("target", TARGETS), ("aspect", ASPECTS), ("polarity", POLARITIES)):
            if item.get(field) not in allowed:
                errs.append(f"bad {field} {item.get(field)}")
        if item.get("aspect") == "other" and not item.get("other_note"):
            errs.append("other without other_note")
    else:
        errs += [f"{field} on non-opinion item" for field in ("target", "aspect", "polarity") if field in item]
    condition = item.get("condition")
    if condition and condition not in (condition_text or evidence_text):
        errs.append(f"condition not in text: {condition!r}")
    if "severe" in item and not isinstance(item["severe"], bool):
        errs.append("severe must be bool")
    return errs


def summary(polarities, kinds):
    """One label for a unit, from the polarities of its opinions about the current product and its kinds:
    NEG > POS > NEU/AMB; without such an opinion 'other_target' (an opinion about something else), else its
    kinds, else 'none'."""
    polarities = set(polarities)
    if "NEG" in polarities:
        return "NEG"
    if "POS" in polarities:
        return "POS"
    if polarities:
        return "NEU/AMB"
    if "opinion" in kinds:
        return "other_target"
    return "/".join(sorted(set(kinds))) or "none"
