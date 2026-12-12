"""Train the unit classifier: early stopping on the dev loss, then temperature calibration on dev.

The dev set (178 reviews) is too small for per-aspect scores, so the stopping signal is the total dev loss.
"""
import json
import random
import time

import torch
import torch.nn.functional as F

from . import classifier as C
from . import paths
from .labels import ASPECTS
from .dataset import load_units


def class_weights(rows, cap):
    """sqrt-inverse-frequency weights of the aspect classes, at most `cap`; None when cap <= 0."""
    if cap <= 0:
        return None
    n = torch.zeros(len(C.CLASSES))
    for r in rows:
        if r.get("inside_other"):
            continue
        for a in ASPECTS:
            if a not in r.get("conflict", []):
                n[C.CLASSES.index(r["current"].get(a, "none"))] += 1
    w = (n[0] / n.clamp_min(1)).sqrt().clamp(1, cap)
    w[0] = 1.0
    return w


def optimizer_and_schedule(model, tc, steps):
    """AdamW with one learning rate for the LoRA weights and one for the heads; linear warm-up, then linear decay to 0.
    -> (optimizer, schedule, number of trained weights)"""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lora = [p for n, p in named if n.startswith("encoder.")]
    head = [p for n, p in named if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": tc["lr_lora"]}, {"params": head, "lr": tc["lr_head"]}],
                            weight_decay=tc["weight_decay"])
    warm = max(1, int(steps * tc["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    return opt, sched, sum(p.numel() for p in lora + head)


def run_epoch(model, loader, device, cfg, opt=None, sched=None, scaler=None, class_weight=None):
    """One pass. With `opt` it trains; without it only measures. -> (loss per known unit, parts)."""
    training = opt is not None
    model.train(training)
    total, parts, n = 0.0, {}, 0
    for b in loader:
        y = {k: v.to(device) for k, v in b["labels"].items()}
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["token_type_ids"].to(device))
        loss, p = C.loss_fn({k: v.float() for k, v in out.items()}, y, cfg["loss_weights"], class_weight)
        if training:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
        k = int(y["known"].sum().item())
        total += loss.item() * k
        n += k
        for name, v in p.items():
            parts[name] = parts.get(name, 0.0) + v * k
    return total / max(n, 1), {name: v / max(n, 1) for name, v in parts.items()}


def fit_temperature(logits, nll):
    """The scalar T in [0.05, 20] minimizing nll(logits / T)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp())
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20))


def calibrate(model, tok, rows, max_len):
    """Temperatures of the aspect head and the kind head, fitted on `rows` (dev). Keeps NLL before/after."""
    out, y = C.logits(model, tok, rows, max_len=max_len, labels=True)
    am, km = y["aspect_mask"].flatten().bool(), y["known"].bool()
    al, at = out["aspects"].flatten(0, 1)[am], y["aspects"].flatten()[am]
    kl, kt = out["kinds"][km], y["kinds"][km]
    a_nll = lambda z: F.cross_entropy(z, at)
    k_nll = lambda z: F.binary_cross_entropy_with_logits(z, kt)
    ta, tk = fit_temperature(al, a_nll), fit_temperature(kl, k_nll)
    return {"t_aspect": ta, "t_kind": tk, "fitted_on": "dev", "units": int(km.sum()),
            "aspect_nll": {"before": float(a_nll(al)), "after": float(a_nll(al / ta))},
            "kind_nll": {"before": float(k_nll(kl)), "after": float(k_nll(kl / tk))}}


def pick_device(name="auto"):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def train(cfg, seed=1, device="auto", limit=None, log=print):
    """cfg = configs/classifier.yaml as a dict. Writes models/runs/<name>-<time>-s<seed>/ and returns its path."""
    random.seed(seed)
    torch.manual_seed(seed)
    device = pick_device(device)
    tc, max_len = cfg["train"], cfg["model"]["max_len"]
    model, tok = C.build(cfg["model"], device)
    merge = cfg.get("merge_aspects")
    train_rows, dev_rows = load_units(tc["splits"], limit, merge), load_units("dev", limit, merge)
    run = paths.RUNS / f'{cfg["name"]}-{time.strftime("%Y%m%d-%H%M%S")}-s{seed}'
    run.mkdir(parents=True, exist_ok=True)

    def loader(rows, shuffle):
        return torch.utils.data.DataLoader(C.UnitDataset(rows, tok, max_len), batch_size=tc["batch_size"], shuffle=shuffle,
                                           collate_fn=C.collate(tok), generator=torch.Generator().manual_seed(seed))
    tr, dv = loader(train_rows, True), loader(dev_rows, False)
    opt, sched, trainable = optimizer_and_schedule(model, tc, len(tr) * tc["epochs"])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    cw = class_weights(train_rows, tc["class_weight_cap"])
    cw = cw.to(device) if cw is not None else None
    log(f"[train] {run.name} device={device} train={len(train_rows)} dev={len(dev_rows)} trainable={trainable:,}")

    best, best_state, bad, history = float("inf"), C.trainable_state(model), 0, []
    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()
        train_loss, _ = run_epoch(model, tr, device, tc, opt, sched, scaler, cw)
        dev_loss, parts = run_epoch(model, dv, device, tc)          # dev loss is always the plain (unweighted) loss
        rec = {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss, "dev_parts": parts,
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        log("[train] " + json.dumps(rec, ensure_ascii=False))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if dev_loss < best - 1e-4:
            best, best_state, bad = dev_loss, C.trainable_state(model), 0
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best_state, strict=False)
    cal = calibrate(model, tok, dev_rows, max_len)
    C.save(model, cfg, run, {"seed": seed, "limit": limit, "best_dev_loss": best, "epochs_run": len(history),
                             "calibration": cal, "train_units": len(train_rows), "dev_units": len(dev_rows)})
    log("[train] calibration " + json.dumps(cal, ensure_ascii=False))
    return run
