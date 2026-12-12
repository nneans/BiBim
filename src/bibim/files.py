"""Reading and writing JSON, JSON lines and YAML. Always UTF-8, Korean left readable in what is written."""
import json
from functools import lru_cache
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@lru_cache(maxsize=None)
def load_yaml(path):
    """The file as a dict, read once: copy it before changing a value."""
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
