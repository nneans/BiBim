"""Run the pipeline on products -> outputs/<product_id>/report.json, units.jsonl

By default each product's reviews are segmented, classified by --model, clustered into reasons and aggregated.
With --saved the predictions an earlier run left in outputs/<product_id>/units.jsonl are reused: nothing is
classified again, and the model of that run is loaded only to pick clauses. Use it after changing phrase picking,
clustering or aggregation.

Reviews that repeat an earlier one (bibim.aggregate.repeats) are left out.

  python scripts/analyze.py 296889036 --device cuda
  python scripts/analyze.py 296889036 --saved
"""
import _setup  # noqa: F401
import argparse

from kiwipiepy import Kiwi

from bibim import aggregate, classifier, clustering, paths, phrases, pipeline
from bibim.files import read_json, read_jsonl, write_json, write_jsonl

OUT = paths.OUTPUTS
CACHE = OUT / "embedding_cache.pkl"
PREDICTION_FIELDS = ("review_id", "month", "unit", "start", "end", "kinds", "opinions", "held", "other", "severe",
                     "confidence")


def load_reviews(product):
    """-> (product name, [{review_id, month, time, text}])"""
    import pandas as pd
    text = pd.read_parquet(paths.ANALYSIS_TEXT, filters=[("product_id", "==", product)])
    meta = pd.read_parquet(paths.CORPUS, columns=["review_id", "product_name", "created_at"],
                           filters=[("product_id", "==", product)]).set_index("review_id")
    reviews = [{"review_id": r.review_id, "month": meta.created_at[r.review_id].strftime("%Y-%m"),
                "time": meta.created_at[r.review_id], "text": r.analysis_text}
               for r in text.itertuples() if isinstance(r.analysis_text, str) and r.analysis_text.strip()]
    return meta.product_name.iloc[0], reviews


def load_saved(product, left_out):
    """-> (the model that made the saved predictions, the saved units)"""
    model = read_json(OUT / product / "report.json")["source"]["model"]
    units = [{k: u[k] for k in PREDICTION_FIELDS if k in u} for u in read_jsonl(OUT / product / "units.jsonl")
             if u["review_id"] not in left_out]
    return model, units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("products", nargs="+")
    ap.add_argument("--model", default="classifier", help="classifier folder under models/, or a path")
    ap.add_argument("--saved", action="store_true", help="reuse the predictions saved in outputs/<product_id>/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hold", type=float, help="override the classifier's hold threshold")
    ap.add_argument("--polarity", help="cluster reasons only for these, e.g. NEG (default: configs/aggregate.yaml)")
    args = ap.parse_args()
    cfg = dict(aggregate.CONFIG)
    if args.polarity:
        cfg["reason_polarities"] = args.polarity.split(",")
    kiwi, models = Kiwi(), {}

    def loaded(model):                                 # each model is loaded once
        if model not in models:
            models[model] = classifier.load(model, args.device)
        return models[model]

    for product in args.products:
        name, reviews = load_reviews(product)
        left_out = aggregate.repeats(reviews, cfg)
        if args.saved:
            model, units = load_saved(product, left_out)
        else:
            model = args.model
            units = pipeline.classify_reviews(kiwi, loaded(model), [r for r in reviews if r["review_id"] not in left_out],
                                              args.hold)
        pick = phrases.picker(kiwi, loaded(model), args.hold)
        report, units = pipeline.analyze(product, name, units, pick, device=args.device, cache=CACHE, cfg=cfg)
        report["source"] = {"model": model, "saved_predictions": args.saved,
                            "reason_polarities": cfg["reason_polarities"],
                            "clustering_config": clustering.CONFIG, "repeats_left_out": len(left_out)}
        write_json(OUT / product / "report.json", report)
        write_jsonl(OUT / product / "units.jsonl", units)
        top = report["aspects"][0] if report["aspects"] else None
        print(f"{product} {name[:24]:24} reviews {report['reviews']:6d} repeats left out {len(left_out):5d} "
              f"aspects {len(report['aspects']):2d} reason groups {sum(len(r['groups']) for r in report['reasons']):4d} "
              f"tests {report['period']['tests']:3d} rising {len(report['rising'])}"
              + (f" | top: {top['aspect']} {top['share']:.0%}" if top else ""), flush=True)


if __name__ == "__main__":
    main()
