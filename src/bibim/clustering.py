"""Reason clustering: within one product, one aspect and one polarity, which opinions give the same reason?

Input is the core phrase of each opinion (bibim.phrases) and its KURE vector (bibim.embed).

Two steps
  pair model  P(two phrases give the same reason), from their cosine distance. A logistic curve fitted on labeled
              phrase pairs (models/pair_model.json). Nothing here is set by hand.
  grouping    phrases are merged bottom-up (average linkage) while the pairs across two groups are, on average,
              more likely the same reason than not: P >= `same_probability` (0.5). Each merge then raises the
              expected number of pairs put right (same reason together, different reasons apart).
              `merge_centers` applies the rule once more to the group centers; it is off (it lumps reasons).

There is no minimum bucket size and no noise class: every opinion lands in a group. A group that fewer than
`min_reviews` reviews mention is not shown by name; those are counted together as 'other'.

  same_probability(dist, model)             P(same reason) for cosine distances
  cluster(vecs, threshold, ..., model)      labels for vectors
  configured(cfg)                           the grouping rule of configs/clustering.yaml as f(vecs) -> labels
  group_bucket(items, vec_of, cfg)          one bucket -> {"groups": [...], "other": {...}, ...}
  group_all(opinions, embed_fn, cfg)        opinions of many buckets -> {(product, aspect, polarity): bucket}

An item is {"review": review id, "phrase": core phrase}. Sizes count distinct reviews, so a review that says
the same thing in two units counts once.

A group carries three working fields that are not for display: "members" (its phrases), "center" (mean vector)
and "review_ids". PRIVATE lists them; drop them before writing a group to a file.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import paths
from .files import load_yaml, read_json

CONFIG = load_yaml(paths.CLUSTERING_CONFIG)
PRIVATE = ("members", "center", "review_ids")


@lru_cache(maxsize=None)
def _read_pair_model(path):
    return read_json(paths.ROOT / path)


def pair_model(cfg=CONFIG):
    """{"intercept", "slope"} of the pair model: cfg["pair_model"] is that dict or a file path from the repository root."""
    m = cfg["pair_model"]
    return m if isinstance(m, dict) else _read_pair_model(m)


def same_probability(dist, model):
    """P(same reason) = sigmoid(intercept + slope * cosine distance)."""
    return 1.0 / (1.0 + np.exp(-(model["intercept"] + model["slope"] * np.asarray(dist, dtype=np.float64))))


def _linkage_labels(vecs, threshold, linkage, model=None):
    from scipy.cluster.hierarchy import fcluster, linkage as build
    from scipy.spatial.distance import pdist
    dist = np.clip(pdist(vecs, metric="cosine"), 0.0, None)
    if model is not None:
        dist = 1.0 - same_probability(dist, model)
    return fcluster(build(dist, method=linkage), t=threshold, criterion="distance") - 1


def centers(vecs, labels, weights=None):
    """Unit mean vector of each label 0..k-1."""
    out = np.zeros((labels.max() + 1, vecs.shape[1]), dtype=np.float32)
    np.add.at(out, labels, vecs if weights is None else vecs * weights[:, None])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def cluster(vecs, threshold, linkage="average", merge=None, model=None):
    """vecs: (n, d) unit vectors -> labels 0..k-1 (numpy int array).

    Groups merge while their dissimilarity <= threshold. The dissimilarity of two phrases is their cosine distance,
    or with `model` 1 - P(same reason): then threshold 0.5 reads 'merge while the pairs across two groups are on
    average more likely the same reason than not'. With `merge`, groups whose mean vectors are within that
    dissimilarity are then joined - one more pass over the group centers, same linkage."""
    if len(vecs) == 1:
        return np.zeros(1, dtype=int)
    labels = _linkage_labels(vecs, threshold, linkage, model)
    if merge is not None and labels.max() > 0:
        labels = _linkage_labels(centers(vecs, labels), merge, linkage, model)[labels]
    return labels


def configured(cfg=CONFIG):
    """The grouping rule of cfg (configs/clustering.yaml) as f(vecs) -> labels."""
    model, t = pair_model(cfg), 1.0 - cfg["same_probability"]
    return lambda vecs: cluster(vecs, t, cfg["linkage"], t if cfg["merge_centers"] else None, model)


def _labels(phrases, counts, vec_of, cfg, cluster_fn):
    """{phrase: group label} for phrases ordered most frequent first. The first `max_points` are grouped directly;
    a rarer one joins the group whose center is nearest when the pair model calls that the same reason, else it
    gets None (no group)."""
    head, tail = phrases[:cfg["max_points"]], phrases[cfg["max_points"]:]
    vecs = np.stack([vec_of[p] for p in head])
    labels = (cluster_fn or configured(cfg))(vecs)
    label_of = dict(zip(head, labels.tolist()))
    if tail:
        cents = centers(vecs, labels, np.array([counts[p] for p in head], dtype=np.float32))
        sims = np.stack([vec_of[p] for p in tail]) @ cents.T
        for p, row in zip(tail, sims):
            best = int(row.argmax())
            label_of[p] = best if same_probability(1 - row[best], pair_model(cfg)) >= cfg["same_probability"] else None
    return label_of


def _group(phrases, counts, vec_of, reviews):
    """One named group. Its representative is the phrase nearest the center (the mention-weighted mean vector)."""
    v = np.stack([vec_of[p] for p in phrases])
    w = np.array([counts[p] for p in phrases], dtype=np.float32)
    center = (v * w[:, None]).sum(0)
    center /= np.linalg.norm(center)
    order = np.argsort(-(v @ center))
    return {"reviews": len(reviews), "mentions": int(w.sum()), "phrases": len(phrases),
            "representative": phrases[int(order[0])],
            "examples": [phrases[int(j)] for j in order[:5]],
            "frequent": [f"{p} ({counts[p]})" for p in sorted(phrases, key=lambda p: -counts[p])[:5]],
            "members": phrases, "center": center, "review_ids": sorted(reviews)}


def group_bucket(items, vec_of, cfg=CONFIG, cluster_fn=None):
    """items: [{"review", "phrase"}]; vec_of: {phrase: unit vector}. -> bucket dict, groups largest first.
    cluster_fn(vecs) -> labels replaces the configured grouping rule (scripts that compare rules use it)."""
    counts = Counter(i["phrase"] for i in items)
    phrases = [p for p, _ in counts.most_common()]
    label_of = _labels(phrases, counts, vec_of, cfg, cluster_fn)
    members, reviews_of = defaultdict(list), defaultdict(set)
    for p in phrases:
        members[label_of[p]].append(p)
    for i in items:
        reviews_of[label_of[i["phrase"]]].add(i["review"])

    groups, named, other_reviews, other_phrases = [], set(), set(), 0
    for label, ps in members.items():
        reviews = reviews_of[label]
        if label is None or len(reviews) < cfg["min_reviews"]:       # too few reviews for a name: counted as 'other'
            other_reviews |= reviews
            other_phrases += len(ps)
        else:
            named |= reviews
            groups.append(_group(ps, counts, vec_of, reviews))
    groups.sort(key=lambda g: (-g["reviews"], g["representative"]))
    all_reviews = {i["review"] for i in items}
    return {"reviews": len(all_reviews), "mentions": len(items), "phrases": len(phrases), "groups": groups,
            "other": {"reviews": len(other_reviews), "phrases": other_phrases},
            "named_share": len(named) / len(all_reviews) if all_reviews else 0.0}


def group_all(opinions, embed_fn, cfg=CONFIG):
    """opinions: [{"product_id", "aspect", "polarity", "review", "phrase"}]; embed_fn(texts) -> unit vectors.
    -> {(product_id, aspect, polarity): bucket}"""
    phrases = list(dict.fromkeys(o["phrase"] for o in opinions))
    vec_of = dict(zip(phrases, embed_fn(phrases)))
    buckets = defaultdict(list)
    for o in opinions:
        buckets[(o["product_id"], o["aspect"], o["polarity"])].append(o)
    return {key: group_bucket(items, vec_of, cfg) for key, items in buckets.items()}
