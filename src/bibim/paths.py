"""Every path in one place. ROOT = the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
SCHEMA = CONFIGS / "schema.json"
SEGMENT_CONFIG = CONFIGS / "segment.yaml"
CLASSIFIER_CONFIG = CONFIGS / "classifier.yaml"
CLAUSES_CONFIG = CONFIGS / "clauses.yaml"
CLUSTERING_CONFIG = CONFIGS / "clustering.yaml"
AGGREGATE_CONFIG = CONFIGS / "aggregate.yaml"

DATA = ROOT / "data"
SILVER = DATA / "silver"                      # LLM annotations under schema 2.1.0 (s0..s7 train pool, sc ceiling)
TESTSHEET = DATA / "testsheet"                # the test sheet labeled under schema 2.1.0 (final.jsonl)
UNITS = DATA / "units" / "units.jsonl"           # training data for the classifier
TESTSHEET_UNITS = DATA / "units" / "testsheet_units.jsonl"
UNITS_STATS = DATA / "units" / "stats.json"

# reviews and human-checked evaluation sets (data/README.md)
CORPUS = DATA / "reviews" / "reviews_normal_canonical.parquet"
ANALYSIS_TEXT = DATA / "reviews" / "analysis_text.parquet"
GOLD300 = DATA / "gold" / "gold-300-final.json"
SHEET = DATA / "gold" / "test-sheet.json"
EXPIRY_TEST = DATA / "gold" / "expiry-test.jsonl"

MODELS = ROOT / "models"                         # encoder/, classifier/, pair_model.json
RUNS = MODELS / "runs"                           # one folder per training run

OUTPUTS = ROOT / "outputs"                       # one folder per analysed product: report.json, units.jsonl

