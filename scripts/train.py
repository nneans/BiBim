"""Train the unit classifier, then score it. The run is written to models/runs/.

  python scripts/train.py --seed 1                                              (configs/classifier.yaml, GPU if there is one)
  python scripts/train.py --device cpu --limit 96 --epochs 1 --max-len 64      (smoke test, no GPU)
"""
import _setup  # noqa: F401
import argparse
import copy

from bibim import evaluation, paths, training
from bibim.files import load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(paths.CLASSIFIER_CONFIG))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", help="run name (default: `name` in the config)")
    ap.add_argument("--limit", type=int, help="smoke test: this many units per split")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    ap.add_argument("--max-len", type=int, help="override model.max_len")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    cfg = copy.deepcopy(load_yaml(args.config))
    if args.name:
        cfg["name"] = args.name
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.max_len:
        cfg["model"]["max_len"] = args.max_len
    run = training.train(cfg, args.seed, args.device, args.limit)
    if not args.no_eval:
        evaluation.evaluate(run, str(training.pick_device(args.device)), limit=args.limit, n_boot=0 if args.limit else None)
    print("[train] done", run)


if __name__ == "__main__":
    main()
