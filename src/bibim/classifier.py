"""Unit classifier: one unit (+ its review as context) -> what the unit says, under schema 2.1.0.

Input   "[CLS] unit [SEP] review [SEP]"   (when too long the review is truncated; the unit only if it does not fit alone)
Encoder KcELECTRA (domain post-trained) + LoRA
Heads on [CLS]
  kinds   5 x yes/no     opinion, fact, greeting, tip, undecidable
  aspects 17 x 5-way     none / POS / NEG / NEU / AMB - opinions about the current product only
  other   yes/no         the unit holds an opinion about another target (other product, seller, unclear)
  severe  yes/no         a current-product opinion is marked severe

Unknown labels are masked, not treated as "none": inside_other units (every head) and conflict aspects (that aspect).

A decision (decide) is per unit {kinds, opinions {aspect: polarity}, held [aspects], confidence, other, severe}.
An aspect whose top probability is below `hold` is held: not an opinion, counted apart.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import paths
from .files import read_json, write_json
from .labels import ASPECTS, KINDS, POLARITIES, SCHEMA

CLASSES = ["none"] + POLARITIES                       # aspect head classes


# ------------------------------------------------------------------ labels and batches
def encode_labels(row):
    """-> tensors. known / aspect_mask 0 = unknown: no loss, no score."""
    known = 0.0 if row.get("inside_other") else 1.0
    conflict = row.get("conflict", [])
    return {"kinds": torch.tensor([float(k in row["kinds"]) for k in KINDS]),
            "aspects": torch.tensor([CLASSES.index(row["current"].get(a, "none")) for a in ASPECTS]),
            "aspect_mask": torch.tensor([float(bool(known) and a not in conflict) for a in ASPECTS]),
            "other": torch.tensor(float(any(o["target"] != "current" for o in row["opinions"]))),
            "severe": torch.tensor(float(bool(row.get("severe")))),
            "known": torch.tensor(known)}


class UnitDataset(torch.utils.data.Dataset):
    """rows need 'unit' and 'review'; with labels=True also the label fields of data/units/units.jsonl."""

    def __init__(self, rows, tokenizer, max_len=256, labels=True):
        self.rows, self.tok, self.max_len, self.labels = rows, tokenizer, max_len, labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            enc = self.tok(r["unit"], r["review"], truncation="only_second", max_length=self.max_len)
        except Exception:      # the tokenizer's error when the unit alone is longer than max_len: cut both then
            enc = self.tok(r["unit"], r["review"], truncation="longest_first", max_length=self.max_len)
        item = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "token_type_ids": enc.get("token_type_ids") or [0] * len(enc["input_ids"])}
        if self.labels:
            item["labels"] = encode_labels(r)
        return item


def collate(tokenizer):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda key, v: torch.tensor([b[key] + [v] * (n - len(b[key])) for b in batch])
        out = {"input_ids": pad("input_ids", tokenizer.pad_token_id), "attention_mask": pad("attention_mask", 0),
               "token_type_ids": pad("token_type_ids", 0)}
        if "labels" in batch[0]:
            out["labels"] = {k: torch.stack([b["labels"][k] for b in batch]) for k in batch[0]["labels"]}
        return out
    return f


# ------------------------------------------------------------------ model
class UnitClassifier(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        h = encoder.config.hidden_size
        self.encoder, self.drop = encoder, nn.Dropout(dropout)
        self.kind_head = nn.Linear(h, len(KINDS))
        self.aspect_head = nn.Linear(h, len(ASPECTS) * len(CLASSES))
        self.flag_head = nn.Linear(h, 2)              # other target, severe

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                         token_type_ids=token_type_ids).last_hidden_state[:, 0]
        h = self.drop(h)
        flags = self.flag_head(h)
        return {"kinds": self.kind_head(h), "aspects": self.aspect_head(h).view(-1, len(ASPECTS), len(CLASSES)),
                "other": flags[:, 0], "severe": flags[:, 1]}


def loss_fn(out, y, weights=None, class_weight=None):
    """Masked sum of the four head losses -> (total, parts). weights: {kinds, aspects, other, severe};
    class_weight: [5] weights of the aspect classes."""
    w = {"kinds": 1.0, "aspects": 1.0, "other": 0.5, "severe": 0.5, **(weights or {})}
    known = y["known"]
    n = known.sum().clamp_min(1)
    bce = lambda logit, gold: F.binary_cross_entropy_with_logits(logit, gold, reduction="none")
    mask = y["aspect_mask"].flatten()
    ce = F.cross_entropy(out["aspects"].flatten(0, 1), y["aspects"].flatten(), weight=class_weight, reduction="none")
    parts = {"kinds": (bce(out["kinds"], y["kinds"]).mean(1) * known).sum() / n,
             "aspects": (ce * mask).sum() / mask.sum().clamp_min(1) * len(ASPECTS),      # per unit, summed over aspects
             "other": (bce(out["other"], y["other"]) * known).sum() / n,
             "severe": (bce(out["severe"], y["severe"]) * known).sum() / n}
    return sum(w[k] * v for k, v in parts.items()), {k: v.item() for k, v in parts.items()}


# ------------------------------------------------------------------ build, save, load
def build(model_cfg, device="cpu"):
    """model_cfg = the `model` block of configs/classifier.yaml -> (UnitClassifier, tokenizer)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer
    path = Path(model_cfg["encoder"])
    path = str(path if path.is_absolute() else paths.ROOT / path)
    tok = AutoTokenizer.from_pretrained(path)
    lora = model_cfg["lora"]
    enc = get_peft_model(AutoModel.from_pretrained(path), LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=list(lora["targets"]), bias="none"))
    return UnitClassifier(enc, model_cfg.get("dropout", 0.1)).to(device), tok


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k in names}


def save(model, cfg, run_dir, info=None):
    """weights.pt (LoRA + heads only) and classifier.json (config, label lists, calibration, ...)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(trainable_state(model), run_dir / "weights.pt")
    write_json(run_dir / "classifier.json", {"config": cfg, "schema": SCHEMA.get("version"), "kinds": KINDS, "aspects": ASPECTS,
                                        "classes": CLASSES, **(info or {})})


def resolve(run):
    """A model given as a path, or as the name of a folder in models/ or models/runs/."""
    run = Path(run)
    if run.exists():
        return run
    return paths.MODELS / run if (paths.MODELS / run).exists() else paths.RUNS / run


def load(run, device="cpu"):
    """-> (UnitClassifier in eval mode on `device`, tokenizer, meta of classifier.json): the `loaded` the functions below take."""
    run = resolve(run)
    meta = read_json(run / "classifier.json")
    if (meta["kinds"], meta["aspects"], meta["classes"]) != (KINDS, ASPECTS, CLASSES):
        raise ValueError(f"{run.name} was trained under schema {meta['schema']}; labels changed since")
    model, tok = build(meta["config"]["model"])
    state = torch.load(run / "weights.pt", map_location="cpu", weights_only=True)
    unexpected = model.load_state_dict(state, strict=False).unexpected_keys
    if unexpected:
        raise ValueError(f"unexpected weights: {unexpected[:5]}")
    return model.to(device).eval(), tok, meta


# ------------------------------------------------------------------ prediction
@torch.no_grad()
def logits(model, tok, rows, batch_size=64, max_len=256, labels=False):
    """Head outputs (and encoded labels) for rows, in order, on CPU. Runs on the device the model is on."""
    device = next(model.parameters()).device
    dl = torch.utils.data.DataLoader(UnitDataset(rows, tok, max_len, labels), batch_size=batch_size, collate_fn=collate(tok))
    outs, ys = [], []
    model.eval()
    for b in dl:
        o = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["token_type_ids"].to(device))
        outs.append({k: v.float().cpu() for k, v in o.items()})
        if labels:
            ys.append(b["labels"])
    cat = lambda xs: {k: torch.cat([x[k] for x in xs]) for k in xs[0]}
    return cat(outs), (cat(ys) if labels else None)


def top_class(out, calibration):
    """Per unit and aspect: (the calibrated probability of the most likely class, the index of that class)."""
    return torch.softmax(out["aspects"] / calibration["t_aspect"], -1).max(-1)


def decide(out, calibration, cfg):
    """out = logits(...); cfg = a `decide` block of configs/classifier.yaml -> one decision per unit."""
    conf, arg = top_class(out, calibration)
    pk = torch.sigmoid(out["kinds"] / calibration["t_kind"])
    po, ps = torch.sigmoid(out["other"]), torch.sigmoid(out["severe"])
    res = []
    for i in range(conf.size(0)):
        opinions, held, confidence = {}, [], {}
        for j, a in enumerate(ASPECTS):
            if conf[i, j] < cfg["hold"]:
                held.append(a)
            elif arg[i, j] != 0:
                opinions[a] = CLASSES[int(arg[i, j])]
            if a in opinions or a in held:
                confidence[a] = round(float(conf[i, j]), 4)
        res.append({"kinds": [k for k, p in zip(KINDS, pk[i]) if p >= cfg["kind_threshold"]],
                    "opinions": opinions, "held": held, "confidence": confidence,
                    "other": bool(po[i] >= cfg["flag_threshold"]), "severe": bool(ps[i] >= cfg["flag_threshold"])})
    return res


def decide_config(meta, hold=None):
    """The `decide` block the run was saved with; `hold` replaces its hold threshold."""
    return {**meta["config"]["decide"], **({"hold": hold} if hold is not None else {})}


def predict(loaded, rows, hold=None, batch_size=64):
    """loaded = load(run, device); rows need 'unit' and 'review' -> the run's decision for each row."""
    model, tok, meta = loaded
    out, _ = logits(model, tok, rows, batch_size, meta["config"]["model"]["max_len"])
    return decide(out, meta["calibration"], decide_config(meta, hold))
