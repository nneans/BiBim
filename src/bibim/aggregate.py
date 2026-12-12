"""Aggregation: one product's statistics from its classified units and reason groups.

What is counted is a review. Inside a review the same (aspect, polarity) counts once, however many units say it.
A buyer who pastes one text under several purchases wrote one review: repeats() names the later copies, and they
are left out before anything is segmented, classified or counted.

A classified unit is a dict
  review_id, month ('YYYY-MM' of the review), unit (text),
  kinds [..], opinions {aspect: POS|NEG|NEU|AMB} (this product only), held [aspect, ..],
  other (an opinion about something else), severe (thrown away / inedible / refund / health)
and `units` must hold every unit of every review of the product, also those without an opinion: the reviews
that said nothing about an aspect are its denominator.

Recent change. 'Recent' is the last `recent_months` calendar months up to the product's last review month;
'earlier' is everything before. For every negative aspect and every negative reason group: one-sided Fisher exact
test (recent rate > earlier rate), then Benjamini-Hochberg over all tests of the product.
"""
from collections import Counter, defaultdict

from . import paths
from .files import load_yaml
from .labels import ASPECTS, POLARITIES
from .clustering import PRIVATE

CONFIG = load_yaml(paths.AGGREGATE_CONFIG)
VERSION = "2"


def repeats(reviews, cfg=CONFIG):
    """reviews: [{review_id, time (datetime), text}] of one product -> ids of the reviews that repeat an earlier one:
    the same text (spacing aside) posted within `repeat_minutes` of its previous copy."""
    window, last, out = 60 * cfg["repeat_minutes"], {}, set()
    for r in sorted(reviews, key=lambda r: r["time"]):
        text = " ".join(r["text"].split())
        if text in last and (r["time"] - last[text]).total_seconds() <= window:
            out.add(r["review_id"])
        last[text] = r["time"]
    return out


def month_range(last, n):
    """The n calendar months ending at `last` ('YYYY-MM'), oldest first."""
    y, m = int(last[:4]), int(last[5:7])
    out = []
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return out[::-1]


def periods(month_of, cfg=CONFIG):
    """month_of: {review_id: month} -> period dict with 'recent' / 'earlier' review sets."""
    months = sorted(set(month_of.values()))
    recent_months = month_range(months[-1], cfg["recent_months"])
    recent = {r for r, m in month_of.items() if m in recent_months}
    earlier = set(month_of) - recent
    earlier_months = [m for m in months if m < recent_months[0]]
    why = None
    if len(earlier_months) < cfg["min_earlier_months"]:
        why = "history_too_short"
    elif not recent or not earlier:
        why = "empty_period"
    return {"first": months[0], "last": months[-1], "recent_months": recent_months, "recent": recent, "earlier": earlier,
            "tested": why is None, "not_tested_because": why}


def benjamini_hochberg(pvalues):
    """-> q-values, same order."""
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: pvalues[i])
    q, smallest = [0.0] * n, 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        smallest = min(smallest, pvalues[i] * n / rank)
        q[i] = smallest
    return q


def change(reviews, period, cfg=CONFIG):
    """reviews: the reviews that say it -> recent / earlier counts and rates; 'p' when it can be tested."""
    r, e = len(reviews & period["recent"]), len(reviews & period["earlier"])
    nr, ne = len(period["recent"]), len(period["earlier"])
    out = {"recent": r, "earlier": e, "per_100_recent": round(100 * r / nr, 3) if nr else None,
           "per_100_earlier": round(100 * e / ne, 3) if ne else None, "p": None, "q": None, "rising": False}
    if not period["tested"]:
        out["test"] = period["not_tested_because"]
    elif r < cfg["min_recent_reviews"]:
        out["test"] = "too_few_recent"
    else:
        from scipy.stats import fisher_exact
        out["p"] = float(fisher_exact([[r, nr - r], [e, ne - e]], alternative="greater")[1])
        out["test"] = "fisher_one_sided"
    return out


def tally(units):
    """Which reviews say what. said: {(aspect, polarity): reviews}; held, severe: {aspect: reviews} (severe counts
    negative opinions only); kinds: units per kind; other, severe_any: reviews; held_units: units with a held aspect."""
    t = {"said": defaultdict(set), "held": defaultdict(set), "severe": defaultdict(set), "kinds": Counter(),
         "other": set(), "severe_any": set(), "held_units": 0}
    for u in units:
        rid = u["review_id"]
        t["kinds"].update(u["kinds"] or ["none"])
        t["held_units"] += bool(u["held"])
        for a, p in u["opinions"].items():
            t["said"][(a, p)].add(rid)
            if u["severe"] and p == "NEG":
                t["severe"][a].add(rid)
        for a in u["held"]:
            t["held"][a].add(rid)
        if u["other"]:
            t["other"].add(rid)
        if u["severe"]:
            t["severe_any"].add(rid)
    return t


def aspect_rows(t, n, period, cfg):
    """One row per aspect that a review speaks of or that was held, in the order of the schema.
    n: reviews of the product. Each row's 'negative' is the recent change of its negative opinions."""
    rows = []
    for a in ASPECTS:
        by_pol = {p: t["said"].get((a, p), set()) for p in POLARITIES}
        reviews = set().union(*by_pol.values())
        if not reviews and not t["held"][a]:
            continue
        total = sum(len(v) for v in by_pol.values())
        rows.append({"aspect": a, "reviews": len(reviews), "share": round(len(reviews) / n, 4),
                     "polarity": {p: len(v) for p, v in by_pol.items()},
                     "polarity_share": {p: round(len(v) / total, 4) if total else 0.0 for p, v in by_pol.items()},
                     "severe_reviews": len(t["severe"][a]), "held_reviews": len(t["held"][a]),
                     "negative": change(by_pol["NEG"], period, cfg)})
    return rows


def reason_rows(buckets, n, period, cfg):
    """One row per bucket, its groups without the working fields. A negative group carries its recent 'change'."""
    rows = []
    for (_, a, p), b in buckets.items():
        groups = []
        for g in b["groups"]:
            row = {k: v for k, v in g.items() if k not in PRIVATE}
            row["share"] = round(g["reviews"] / b["reviews"], 4)
            row["per_100_reviews"] = round(100 * g["reviews"] / n, 3)
            if p == "NEG":
                row["change"] = change(set(g["review_ids"]), period, cfg)
            groups.append(row)
        rows.append({"aspect": a, "polarity": p, "reviews": b["reviews"], "phrases": b["phrases"],
                     "named_share": round(b["named_share"], 4), "other": b["other"], "groups": groups})
    return rows


def build(product_id, name, units, buckets, cfg=CONFIG):
    """units: classified units of the product; buckets: {(product_id, aspect, polarity): bucket} from clustering.group_all."""
    month_of = {u["review_id"]: u["month"] for u in units}
    period = periods(month_of, cfg)
    n = len(month_of)
    t = tally(units)
    aspects, reasons = aspect_rows(t, n, period, cfg), reason_rows(buckets, n, period, cfg)

    # every negative aspect and every negative reason group is one test; q and 'rising' are written into them
    tests = [r["negative"] for r in aspects] + [g["change"] for r in reasons if r["polarity"] == "NEG" for g in r["groups"]]
    testable = [x for x in tests if x["p"] is not None]
    for x, q in zip(testable, benjamini_hochberg([x["p"] for x in testable])):
        x["q"], x["rising"] = q, q < cfg["alpha"]

    aspects.sort(key=lambda r: -r["reviews"])
    reasons.sort(key=lambda r: (r["polarity"] != "NEG", -r["reviews"]))
    rising = [{"what": "aspect", "aspect": r["aspect"], **r["negative"]} for r in aspects if r["negative"]["rising"]]
    rising += [{"what": "reason", "aspect": r["aspect"], "representative": g["representative"], **g["change"]}
               for r in reasons if r["polarity"] == "NEG" for g in r["groups"] if g["change"]["rising"]]
    rising.sort(key=lambda r: r["q"])

    return {"report_version": VERSION, "product_id": product_id, "name": name, "reviews": n, "units": len(units),
            "months": dict(sorted(Counter(month_of.values()).items())),
            "period": {"first": period["first"], "last": period["last"], "recent_months": period["recent_months"],
                       "recent_reviews": len(period["recent"]), "earlier_reviews": len(period["earlier"]),
                       "tested": period["tested"], "not_tested_because": period["not_tested_because"],
                       "tests": len(testable)},
            "kinds": dict(t["kinds"]), "held_units": t["held_units"],
            "other_target_reviews": len(t["other"]), "severe_reviews": len(t["severe_any"]),
            "aspects": aspects, "reasons": reasons, "rising": rising}
