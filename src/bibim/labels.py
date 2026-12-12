"""The label lists of schema 2.1.0 (configs/schema.json)."""
from . import paths
from .files import read_json

SCHEMA = read_json(paths.SCHEMA)
KINDS = list(SCHEMA["kinds"])                              # opinion, fact, greeting, tip, undecidable
ASPECTS = [a["code"] for a in SCHEMA["aspects"]]           # 16 + other
POLARITIES = list(SCHEMA["polarities"])                    # POS, NEG, NEU, AMB
TARGETS = list(SCHEMA["targets"])                          # current, other, seller, unclear
