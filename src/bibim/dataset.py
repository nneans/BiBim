"""Silver review annotations (schema 2.1.0) -> labels on units: the classifier's training data.

An item belongs to the last unit its evidence touches (Korean puts the verdict last).
Row fields
  kinds        kinds of the items the unit owns; [] = context piece
  opinions     its opinion items, deduplicated: aspect, polarity, target, severe, condition, other_note, evidence
  current      {aspect: polarity} over target=current opinions (what the statistics count)
  severe       aspects with a severe current-product opinion
  conflict     aspects with two polarities in this unit: no single label, masked in training
  inside_other the unit owns nothing but lies inside an item owned by a later unit: its labels are unknown,
               not "nothing", so it is masked in training and evaluation

  build(kiwi) / stats(rows, counters)   the rows of data/units/units.jsonl and their counts
  testsheet_rows(kiwi)                  the test sheet items on the same units
  load_units(...) / load_testsheet(...) those two files read back, optionally with aspects merged
"""
from collections import Counter, defaultdict

from . import paths
from .files import read_jsonl
from .splits import excluded_why, product_split
from .segment import split

TRAIN_SHARDS = [f"s{i}" for i in range(8)]       # sc is the ceiling/test shard and never trains


def silver_reviews(shards=TRAIN_SHARDS):
    """(review, items) per annotated review. The 50 overlap reviews sit in s0..s5: the first copy is kept."""
    seen = set()
    for shard in shards:
        inputs = {r["review_id"]: r for r in read_jsonl(paths.SILVER / f"{shard}.input.jsonl")}
        for out in read_jsonl(paths.SILVER / f"{shard}.output.jsonl"):
            if out["review_id"] not in seen:
                seen.add(out["review_id"])
                yield {**inputs[out["review_id"]], "shard": shard}, out["items"]


def locate(text, item):
    """Character span of the item's evidence (its occurrence-th match, default first), or None."""
    at = -1
    for _ in range(item.get("occurrence") or 1):
        at = text.find(item["evidence"], at + 1)
        if at < 0:
            return None
    return at, at + len(item["evidence"])


def touched(units, span):
    return [i for i, (s, e) in enumerate(units) if min(e, span[1]) > max(s, span[0])]


def attach(text, units, items):
    """-> (owned: {unit index: [items]}, inside: {unit indexes lying in an item owned later}, items not found)."""
    owned, inside, lost = defaultdict(list), set(), 0
    for it in items:
        span = locate(text, it)
        if span is None:
            lost += 1
            continue
        hit = touched(units, span)
        owned[hit[-1]].append(it)
        inside.update(hit[:-1])
    return owned, inside, lost


def unit_row(review, start, end, items, inside):
    ops, seen = [], set()
    for it in items:
        key = (it.get("aspect"), it.get("polarity"), it.get("target"))
        if it["kind"] != "opinion" or key in seen:
            continue
        seen.add(key)
        ops.append({"aspect": it["aspect"], "polarity": it["polarity"], "target": it["target"],
                    "severe": bool(it.get("severe")), "condition": it.get("condition") or None,
                    "other_note": it.get("other_note") or None, "evidence": it["evidence"]})
    pols = defaultdict(set)
    for o in ops:
        if o["target"] == "current":
            pols[o["aspect"]].add(o["polarity"])
    rid, pid, text = str(review["review_id"]), str(review["product_id"]), review["text"]
    split_name, fold = product_split(pid)
    return {"unit_id": f"{rid}:{start}-{end}", "review_id": rid, "product_id": pid, "product": review.get("product"),
            "split": split_name, "fold": fold, "stratum": review.get("stratum"), "shard": review.get("shard"),
            "start": start, "end": end, "unit": text[start:end], "review": text,
            "kinds": sorted({it["kind"] for it in items}), "opinions": ops,
            "current": {a: next(iter(p)) for a, p in pols.items() if len(p) == 1},
            "severe": sorted({o["aspect"] for o in ops if o["severe"] and o["target"] == "current"}),
            "conflict": sorted(a for a, p in pols.items() if len(p) > 1),
            "inside_other": bool(inside and not items)}


def build(kiwi):
    """-> (rows, counters). Reviews overlapping an evaluation set are dropped."""
    rows, c = [], Counter()
    for review, items in silver_reviews():
        c["reviews_in"] += 1
        why = excluded_why(review["review_id"], review["text"])
        if why:
            c["dropped:" + why] += 1
            continue
        text = review["text"]
        units = split(kiwi, text)
        owned, inside, lost = attach(text, units, items)
        c["items"] += len(items) - lost
        c["dropped:item_evidence_not_found"] += lost
        rows += [unit_row(review, s, e, owned.get(i, []), i in inside) for i, (s, e) in enumerate(units)]
    return rows, c


def stats(rows, counters):
    by, aspects = defaultdict(Counter), defaultdict(Counter)
    reviews, products = defaultdict(set), defaultdict(set)
    for r in rows:
        s = by[r["split"]]
        reviews[r["split"]].add(r["review_id"]); products[r["split"]].add(r["product_id"])
        s["units"] += 1
        s["inside_other"] += r["inside_other"]
        s["context_units"] += not r["kinds"] and not r["inside_other"]
        s["conflict_units"] += bool(r["conflict"])
        s["severe_units"] += bool(r["severe"])
        for k in r["kinds"]:
            s["kind:" + k] += 1
        for o in r["opinions"]:
            s["target:" + o["target"]] += 1
        for a, p in r["current"].items():
            aspects[a][f'{r["split"]}:{p}'] += 1
    names = list(products)
    leak = set().union(*[products[a] & products[b] for a in names for b in names if a < b]) if len(names) > 1 else set()
    return {"input": dict(counters), "reviews": {k: len(v) for k, v in reviews.items()},
            "products": {k: len(v) for k, v in products.items()}, "product_leak_between_splits": len(leak),
            "units": {k: dict(v) for k, v in by.items()},
            "aspect_polarity_current": {a: dict(sorted(v.items())) for a, v in sorted(aspects.items())}}


def testsheet_rows(kiwi):
    """Test sheet items (base cuts) -> the unit that contains each. split() only joins base pieces, so there is
    exactly one. Where it is larger (`widened`) the extra text has no gold label: score those apart."""
    out = []
    for r in read_jsonl(paths.TESTSHEET / "final.jsonl"):
        text, at = r["review"], r["review"].find(r["unit"])
        owner = [(s, e) for s, e in split(kiwi, text) if s <= at and at + len(r["unit"]) <= e]
        assert at >= 0 and len(owner) == 1, r["id"]
        s, e = owner[0]
        out.append({"id": r["id"], "review": text, "sheet_unit": r["unit"], "start": s, "end": e, "unit": text[s:e],
                    "widened": (e - s) != len(r["unit"]), "items": r["items"], "summary": r["summary"],
                    "label_source": r["label_source"], "human_old": r["human_old"]})
    return out


def merge_aspects(row, mapping):
    """The row with aspects renamed as `mapping` says ({from: to}, `merge_aspects` of configs/classifier.yaml).
    Two polarities landing on one aspect make it a conflict, i.e. unknown."""
    if not mapping:
        return row
    name = lambda a: mapping.get(a, a)
    current, conflict = {}, {name(a) for a in row.get("conflict", [])}
    for a, p in row["current"].items():
        if current.setdefault(name(a), p) != p:
            conflict.add(name(a))
    return {**row, "current": {a: p for a, p in current.items() if a not in conflict}, "conflict": sorted(conflict),
            "severe": sorted({name(a) for a in row.get("severe") or []}),
            "opinions": [{**o, "aspect": name(o["aspect"])} if "aspect" in o else o for o in row["opinions"]]}


def load_units(splits=None, limit=None, merge=None):
    """Rows of data/units/units.jsonl, optionally only some splits ('train' | 'dev' | 'test')."""
    wanted = {splits} if isinstance(splits, str) else set(splits) if splits else None
    rows = [merge_aspects(r, merge) for r in read_jsonl(paths.UNITS) if wanted is None or r["split"] in wanted]
    return rows[:limit] if limit else rows


def load_testsheet(limit=None, merge=None):
    """Rows of data/units/testsheet_units.jsonl, the aspects of their items renamed as `merge` says."""
    merge = merge or {}
    return [{**x, "items": [{**o, "aspect": merge.get(o["aspect"], o["aspect"])} if o.get("aspect") else o for o in x["items"]]}
            for x in read_jsonl(paths.TESTSHEET_UNITS)[:limit or None]]
