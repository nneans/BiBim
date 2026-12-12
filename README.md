<div align="center">

# BiBim

![BiBim framework](assets/framework.svg)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![KcELECTRA](https://img.shields.io/badge/Encoder-KcELECTRA%20%2B%20LoRA-orange)
![KURE](https://img.shields.io/badge/Embedding-KURE--v1-yellow)
![Kiwi](https://img.shields.io/badge/Tokenizer-Kiwi-green)

</div>

## Overview

- **Company** &nbsp; BB INNOVATION Co., Ltd.
- **Data** &nbsp; 642,172 customer reviews of 539 products, 2025.01 – 2026.10
- **Task** &nbsp; Aspect-based sentiment analysis and complaint reason analysis of the reviews
- **Output** &nbsp; Per-product report: what customers like or dislike, why they complain, which complaints are rising

## Repository layout

```
src/bibim/              the pipeline package
  segment.py, segment_rules.py       segmentation
  classifier.py                      unit classifier: model, save/load, prediction
  training.py, evaluation.py         training and evaluation of the classifier
  dataset.py, splits.py              training data from annotated reviews, product-level splits
  clauses.py, phrases.py             phrase extraction
  embed.py                           KURE embedding
  clustering.py                      reason clustering
  aggregate.py                       per-product statistics and rising complaints
  pipeline.py                        stages wired together
scripts/
  analyze.py             run the full pipeline on products  -> outputs/<product_id>/
  build_dataset.py       build unit-level training data      -> data/units/
  train.py               train a new classifier              -> models/runs/<run>/
  evaluate.py            score a trained classifier
configs/               label schema and per-stage settings (segment, classifier, clauses, clustering, aggregate)
models/
  encoder/               domain-adapted KcELECTRA encoder (weights via Git LFS)
  classifier/            trained unit classifier used by the pipeline (LoRA + heads)
  pair_model.json        reason clustering pair model
data/README.md         expected data files (data not included)
```
