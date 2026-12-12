"""The whole flow for one product: reviews -> units -> classified units -> core phrases -> vectors
-> reason groups -> report.

  classify_reviews(kiwi, loaded, reviews) segmentation + classification: reviews -> classified units
                                          (loaded = classifier.load(model, device))
  analyze(product_id, name, units, pick)   the rest: classified units -> report (bibim.aggregate describes a classified unit)
"""
from . import aggregate, clustering
from .embed import embed


def classify_reviews(kiwi, loaded, reviews, hold=None, batch_size=64):
    """reviews: [{review_id, month, text}] -> classified units, every unit of every review.
    hold: instead of the classifier's own hold threshold."""
    from . import classifier, segment             # torch is needed only here, not for analyze()
    rows = [{"review_id": r["review_id"], "month": r["month"], "unit": r["text"][s:e], "review": r["text"], "start": s, "end": e}
            for r in reviews for s, e in segment.split(kiwi, r["text"])]
    for row, d in zip(rows, classifier.predict(loaded, rows, hold, batch_size)):
        row.update(kinds=d["kinds"], opinions=d["opinions"], held=d["held"], other=d["other"], severe=d["severe"],
                   confidence=d["confidence"])
        del row["review"]
    return rows


def analyze(product_id, name, units, pick, device="cpu", cache=None, cfg=aggregate.CONFIG, clustering_cfg=clustering.CONFIG):
    """pick(units, wanted aspects per unit) -> [{aspect: core phrase}]: bibim.phrases.picker (the classifier chooses the
    clause).
    -> (report, units with 'phrases' {aspect: core phrase} added where a reason is grouped)."""
    wanted = [[a for a, p in u["opinions"].items() if p in cfg["reason_polarities"]] for u in units]
    with_reason = [(u, w) for u, w in zip(units, wanted) if w]
    picked = pick([u for u, _ in with_reason], [w for _, w in with_reason]) if with_reason else []
    opinions = []
    for (u, w), phrases in zip(with_reason, picked):
        u["phrases"] = phrases
        opinions += [{"product_id": product_id, "aspect": a, "polarity": u["opinions"][a], "review": u["review_id"],
                      "phrase": phrases[a]} for a in w]
    buckets = clustering.group_all(opinions, lambda texts: embed(texts, device=device, cache=cache), clustering_cfg) if opinions else {}
    return aggregate.build(product_id, name, units, buckets, cfg), units
