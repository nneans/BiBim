"""Build the classifier's data: data/units/units.jsonl (training units), stats.json, testsheet_units.jsonl.

  python scripts/build_dataset.py
"""
import _setup  # noqa: F401
import json

from kiwipiepy import Kiwi

from bibim import dataset, paths
from bibim.files import write_json, write_jsonl


def main():
    kiwi = Kiwi()
    rows, counters = dataset.build(kiwi)
    write_jsonl(paths.UNITS, rows)
    stats = dataset.stats(rows, counters)
    write_json(paths.UNITS_STATS, stats)
    print(json.dumps({k: stats[k] for k in ("input", "reviews", "products", "product_leak_between_splits")}, ensure_ascii=False))

    sheet = dataset.testsheet_rows(kiwi)
    write_jsonl(paths.TESTSHEET_UNITS, sheet)
    print("test sheet:", len(sheet), "items,", sum(r["widened"] for r in sheet), "in a widened unit")


if __name__ == "__main__":
    main()
