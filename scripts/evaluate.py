"""Score a trained classifier again, e.g. with another hold threshold.

  python scripts/evaluate.py --model classifier --device cuda --hold 0.6
"""
import _setup  # noqa: F401
import argparse

from bibim import evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="classifier", help="folder under models/ or models/runs/, or a path")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hold", type=float, help="override decide.hold")
    ap.add_argument("--boot", type=int, help="override eval.bootstrap")
    args = ap.parse_args()
    evaluation.evaluate(args.model, args.device, args.hold, args.boot)


if __name__ == "__main__":
    main()
