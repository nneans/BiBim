# data

Review data is customer data and is not included in this repository. The code expects these files (paths in `src/bibim/paths.py`):

| Path | Contents | Used by |
| --- | --- | --- |
| `reviews/reviews_normal_canonical.parquet` | Reviews with product id, product name and date | `analyze.py` |
| `reviews/analysis_text.parquet` | Cleaned review text and purchase id per review | `analyze.py`, `build_dataset.py` |
| `silver/s*.output.jsonl` | LLM-annotated training reviews (`configs/schema.json`) | `build_dataset.py` |
| `gold/`, `testsheet/final.jsonl` | Human-checked evaluation sets, excluded from training | `build_dataset.py` |
| `units/` | Unit-level training and evaluation data | written by `build_dataset.py`, read by `train.py`, `evaluate.py` |
