"""Product-grouped split and the reviews that may never train.

A product belongs to one split, decided only by a hash of its id (stable when data grows):
test 15% / dev 10% / train 75% of products, plus a 5-way fold for cross-validation on train+dev.
"""
import hashlib
import re
from functools import lru_cache

from . import paths
from .files import read_json, read_jsonl

SPLIT_SALT, FOLD_SALT = "bibi-v2-split", "bibi-v2-fold"   # fixed strings: changing one reshuffles every split
TEST_PERMILLE, DEV_PERMILLE, N_FOLDS = 150, 100, 5


def _bucket(salt, product_id, mod):
    return int(hashlib.sha256(f"{salt}:{product_id}".encode()).hexdigest(), 16) % mod


def product_split(product_id):
    """-> (split, fold). fold is None for test products."""
    b = _bucket(SPLIT_SALT, str(product_id), 1000)
    split = "test" if b < TEST_PERMILLE else "dev" if b < TEST_PERMILLE + DEV_PERMILLE else "train"
    return split, None if split == "test" else _bucket(FOLD_SALT, str(product_id), N_FOLDS)


_NORM = re.compile(r"[\s.!~,?ㅎㅋㅠㅜ^]+")


def norm_text(text):
    """Text without whitespace, punctuation and laughter, to catch the same review posted twice."""
    return _NORM.sub("", text or "")


@lru_cache(maxsize=1)
def _purchases():
    import pandas as pd
    df = pd.read_parquet(paths.ANALYSIS_TEXT, columns=["review_id", "purchase_id"]).dropna(subset=["purchase_id"])
    return dict(zip(df.review_id.astype(str), df.purchase_id))


def purchase_of(review_id):
    return _purchases().get(str(review_id))


@lru_cache(maxsize=1)
def eval_exclusions():
    """gold-300, the 400 test-sheet reviews and the expiry test reviews; plus their purchases (a review and its
    one-month follow-up share a purchase) and their normalized texts."""
    rids, texts = set(), set()
    for r in read_json(paths.GOLD300)["reviews"]:
        rids.add(str(r["review_id"])); texts.add(norm_text(r["text"]))
    for i in read_json(paths.SHEET)["items"]:
        rids.add(str(i["review_id"])); texts.add(norm_text(i["review"]))
    for r in read_jsonl(paths.EXPIRY_TEST):
        rids.add(str(r["review_id"])); texts.add(norm_text(r["analysis_text"]))
    texts.discard("")
    return {"review_ids": frozenset(rids), "purchase_ids": frozenset({purchase_of(r) for r in rids} - {None}),
            "texts": frozenset(texts)}


def excluded_why(review_id, text):
    """None if the review may train, else the reason."""
    ex = eval_exclusions()
    rid = str(review_id)
    return ("eval_review" if rid in ex["review_ids"] else
            "eval_purchase" if purchase_of(rid) in ex["purchase_ids"] else
            "eval_text" if norm_text(text) in ex["texts"] else None)
