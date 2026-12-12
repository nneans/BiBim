"""BiBim: review -> units -> unit classifier (KcELECTRA + LoRA) -> core phrases -> reason clusters -> per-product statistics.
No LLM at inference.

paths          every path
cpu            keeps the process on the stable cores of the analysis PC
files          reading and writing json, jsonl, yaml
labels         the label lists of the schema (kinds, aspects, polarities, targets)
segment_rules  where a review is cut (sentence ends, connective endings)
segment        segmentation: those cuts, with pieces that cannot stand alone joined back
annotations    format rules of an annotation item; the one summary label of a unit
splits         product-grouped train/dev/test and the reviews that may never train
dataset        review annotations -> labels on units (the classifier's training data), and reading them back
classifier     unit classifier: model, label encoding, loss, save and load, decisions (with hold)
training       training loop, early stopping, calibration
evaluation     scores of the decisions; evaluate a trained model
bootstrap      product-clustered confidence intervals
clauses        phrase extraction: remove filler words, cut clauses
phrases        phrase extraction: the classifier picks the clause of each opinion
embed          KURE embeddings
clustering     reason clustering within one product, aspect and polarity
aggregate      per-product statistics and recent rises
pipeline       the stages in order for one product
"""
