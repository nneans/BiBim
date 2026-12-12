"""Score the classifier's decisions (bibim.classifier.decide) against labeled units.

Scores   micro F1 over (aspect, polarity) pairs, NEG pairs, aspects; kinds; other target; severe.
         Units with unknown labels (inside_other) and conflict aspects are left out on both sides.

  score_units(rows, decisions)    against the unit rows of data/units/units.jsonl
  score_sheet(items, decisions)   against the test sheet
  evaluate(model)                 a trained model on dev, T3 and the test sheet -> eval.json, predictions.json
"""
from collections import defaultdict

from . import classifier as C
from .annotations import summary
from .bootstrap import f1_with_ci, mean_with_ci, prf
from .files import write_json
from .labels import ASPECTS, KINDS
from .dataset import load_testsheet, load_units


def _counts(gold, pred):
    return [len(gold & pred), len(pred - gold), len(gold - pred)]


def _yes_no_f1(golds, preds):
    """F1 of a yes/no label, no interval."""
    return f1_with_ci([[int(g and p), int(p and not g), int(g and not p)] for g, p in zip(golds, preds)], n_boot=0)


def score_pairs(golds, preds, clusters, n_boot):
    """golds/preds: per unit a set of (aspect, polarity)."""
    neg = lambda s: {a for a, p in s if p == "NEG"}
    asp = lambda s: {a for a, _ in s}
    return {"pair": f1_with_ci([_counts(g, p) for g, p in zip(golds, preds)], clusters, n_boot),
            "neg_pair": f1_with_ci([_counts(neg(g), neg(p)) for g, p in zip(golds, preds)], clusters, n_boot),
            "aspect": f1_with_ci([_counts(asp(g), asp(p)) for g, p in zip(golds, preds)], clusters, n_boot)}


def score_units(rows, decisions, n_boot=1000):
    """rows = labeled units (data/units/units.jsonl). Product-clustered intervals."""
    keep = [i for i, r in enumerate(rows) if not r.get("inside_other")]
    rows, decisions = [rows[i] for i in keep], [decisions[i] for i in keep]
    clusters = [r["product_id"] for r in rows]
    golds = [set(r["current"].items()) for r in rows]
    preds = [{(a, p) for a, p in d["opinions"].items() if a not in r.get("conflict", [])} for r, d in zip(rows, decisions)]
    res = {"units": len(rows), **score_pairs(golds, preds, clusters, n_boot)}
    res["kinds"] = {k: _yes_no_f1([k in r["kinds"] for r in rows], [k in d["kinds"] for d in decisions]) for k in KINDS}
    res["other_target"] = _yes_no_f1([any(o["target"] != "current" for o in r["opinions"]) for r in rows],
                                     [d["other"] for d in decisions])
    res["severe"] = _yes_no_f1([bool(r["severe"]) for r in rows], [d["severe"] for d in decisions])
    res["held"] = {"aspect_slots": sum(len(d["held"]) for d in decisions),
                   "units_with_hold": sum(bool(d["held"]) for d in decisions),
                   "gold_opinions_held": sum(a in d["held"] for g, d in zip(golds, decisions) for a, _ in g)}
    per = defaultdict(lambda: [0, 0, 0])
    for g, p in zip(golds, preds):
        for i, pairs in enumerate((g & p, p - g, g - p)):
            for a, _ in pairs:
                per[a][i] += 1
    res["per_aspect_pair"] = {a: {**prf(*per[a]), "gold": sum(a == x for g in golds for x, _ in g)} for a in ASPECTS if a in per}
    return res


def score_sheet(items, decisions, n_boot=1000):
    """Test sheet (data/units/testsheet_units.jsonl), split by label source; widened units apart."""
    def part(index):
        if not index:
            return None
        golds = [{(o["aspect"], o["polarity"]) for o in items[i]["items"]
                  if o["kind"] == "opinion" and o.get("target") == "current"} for i in index]
        preds = [set(decisions[i]["opinions"].items()) for i in index]
        hits = [summary(decisions[i]["opinions"].values(), decisions[i]["kinds"]) == items[i]["summary"] for i in index]
        return {"items": len(index), **score_pairs(golds, preds, None, n_boot),
                "summary_accuracy": mean_with_ci(hits, None, n_boot)}
    same = [i for i, x in enumerate(items) if not x["widened"]]
    out = {"same_unit": part(same), "widened": part([i for i, x in enumerate(items) if x["widened"]])}
    for source in sorted({x["label_source"] for x in items}):
        out[source] = part([i for i in same if items[i]["label_source"] == source])
    return out


def evaluate(run, device="cpu", hold=None, n_boot=None, limit=None, log=print):
    """Score a trained run on dev, T3 (silver test split) and the test sheet -> eval.json, predictions.json."""
    run = C.resolve(run)
    loaded = C.load(run, device)
    meta = loaded[2]
    cfg = meta["config"]
    n_boot = cfg["eval"]["bootstrap"] if n_boot is None else n_boot
    merge = cfg.get("merge_aspects") or {}
    res = {"run": run.name, "decide": C.decide_config(meta, hold), "calibration": meta["calibration"]}
    preds = {}
    for name, split in (("dev", "dev"), ("T3", "test")):
        rows = load_units(split, limit, merge)
        decisions = C.predict(loaded, rows, hold)
        res[name] = score_units(rows, decisions, n_boot)
        preds[name] = [{"unit_id": r["unit_id"], **d} for r, d in zip(rows, decisions)]
    sheet = load_testsheet(limit, merge)
    decisions = C.predict(loaded, sheet, hold)
    res["test_sheet"] = score_sheet(sheet, decisions, n_boot)
    preds["test_sheet"] = [{"id": x["id"], **d} for x, d in zip(sheet, decisions)]
    write_json(run / "eval.json", res)
    write_json(run / "predictions.json", preds, indent=None)
    _log_scores(res, log)
    return res


def _log_scores(res, log):
    f = lambda d: "n/a" if not d or d.get("f1") is None else f'{d["f1"]:.3f}'
    log(f'[eval] {res["run"]} hold={res["decide"]["hold"]}')
    for name in ("dev", "T3"):
        r = res[name]
        log(f'[eval] {name}: pair F1 {f(r["pair"])} ci {r["pair"]["f1_ci95"]} | NEG {f(r["neg_pair"])} | aspect {f(r["aspect"])}'
            f' | opinion kind {f(r["kinds"]["opinion"])} | gold opinions held {r["held"]["gold_opinions_held"]}')
    for name, r in res["test_sheet"].items():
        if r:
            log(f'[eval] sheet/{name} (n={r["items"]}): pair F1 {f(r["pair"])} | NEG {f(r["neg_pair"])}'
                f' | summary accuracy {r["summary_accuracy"]["value"]:.3f}')
