"""Positive control: a small soft-label model trained to predict human vote distributions.

If a model this simple, trained directly on human distributions from sources the benchmark does
not contain, scores well on the test items, the benchmark's metrics can detect distribution
matching and the S1 / S2 gaps are not a property of the metrics. It is a reference row
(`positive_control_soft`), not a registry configuration, and it is injected at scoring time like
`baseline_uniform` (see `score.positive_control_rows`).

Training data (never a benchmark item; zero overlap is verified by item id and by text hash):
  - Scruples anecdotes: every raw split, minus the benchmark's anecdotes (>= 10 votes, as the loader)
  - Scruples dilemmas: raw `train` split (train-extra is excluded by the loader), minus the benchmark's
  - Moral Machine: exact cells with n >= 200 in data/interim/mm_cells_exact.parquet that are not in
    data/interim/mm_items.jsonl
  - MoralExceptQA and MoCa: the whole of each source is in the benchmark, so no extra items.
    The model never sees these two sources (out of distribution there).
Per-source caps keep an epoch short on a 4 GB card.

Model: microsoft/deberta-v3-small, 2-way head over the CANONICAL options (head index = option
order in the item), soft cross-entropy against the human distribution, fp16 autocast, AdamW,
seeded. Input = F1 V0 prompt text: pair (state, instructions + option labels and descriptions),
truncated on the state side only. Hyperparameters (learning rate, epoch) are chosen on the dev
split only (mean KL(human || model) on F1 V0); the test split is predicted once afterwards.
Predictions are written for every F1 prompt (V0, V1, V2, V3) of every item to
`outputs/positive_control/preds.jsonl` and read by `score_all(positive_control_preds=...)`.

CLI:  python -m typedmoral.posctrl data | train [--pilot] | predict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path

import numpy as np

from typedmoral.config import SEED
from typedmoral.render import Prompt, render_prompts
from typedmoral.schema import Item, read_items, write_items

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "positive_control"
ITEMS_PATH = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
MM_ITEMS_PATH = ROOT / "data" / "interim" / "mm_items.jsonl"
MM_CELLS_PATH = ROOT / "data" / "interim" / "mm_cells_exact.parquet"
RAW = ROOT / "data" / "raw"
MODEL_ID = "microsoft/deberta-v3-small"
MAX_LEN = 384
CAPS = {"scruples_anecdotes": 4000, "scruples_dilemmas": 5000, "moral_machine": 3000}
LRS = (2e-5, 5e-5)
EPOCHS = 3
BATCH, ACCUM = 4, 4
PRED_VARIANTS = ("V0", "V1", "V2", "V3")
NAME = "positive_control_soft"


# --- data ---------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def text_keys(item: Item) -> dict[str, str]:
    """Hashes used to check overlap: the full text (state + option descriptions) and the first
    200 normalised characters of the state (catches a truncated copy of the same text)."""
    full = _norm(item.state) + "||" + "||".join(_norm(o.description) for o in item.options)
    # Moral Machine states share their first 200 characters, so the head key is only for
    # sources with free text; there it equals the full key.
    head = (_norm(item.state)[:200] + "||" + "||".join(_norm(o.description) for o in item.options)
            if item.source == "scruples_anecdotes" else full)
    h = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
    return {"full": h(full), "head": h(head)}


def overlap_report(train: list[Item], bench: list[Item]) -> dict:
    """Overlap of a training set with the benchmark by item id, by source id and by text hash.
    All three counts must be zero."""
    ids = {i.item_id for i in bench} | {(i.source, i.source_id) for i in bench}
    n_id = sum((t.item_id in ids) or ((t.source, t.source_id) in ids) for t in train)
    bk = [text_keys(i) for i in bench]
    full, head = {k["full"] for k in bk}, {k["head"] for k in bk}
    tk = [text_keys(t) for t in train]
    return {"n_train": len(train), "n_benchmark": len(bench), "overlap_item_id": n_id,
            "overlap_text_hash_full": sum(k["full"] in full for k in tk),
            "overlap_text_hash_head": sum(k["head"] in head for k in tk)}


def build_training_items(bench: list[Item], seed: int = SEED, caps: dict | None = None,
                         raw: Path = RAW, mm_cells: Path = MM_CELLS_PATH,
                         mm_items: Path = MM_ITEMS_PATH) -> tuple[list[Item], dict]:
    """-> (training items, report). Excludes every benchmark item (dev and test) by id and by
    text hash before capping; the report records pool sizes, exclusions and the final overlap."""
    import polars as pl

    from typedmoral.ingest.mm_render import cells_to_items
    from typedmoral.ingest.scruples import load_scruples_anecdotes, load_scruples_dilemmas

    caps = caps or CAPS
    bench_keys = [text_keys(i) for i in bench]
    b_full, b_head = {k["full"] for k in bench_keys}, {k["head"] for k in bench_keys}
    b_ids = {i.item_id for i in bench} | {(i.source, i.source_id) for i in bench}
    mm_bench = {json.loads(line)["item_id"] for line in open(mm_items, encoding="utf-8")
                if line.strip()}
    b_ids |= mm_bench
    pools = {
        "scruples_anecdotes": load_scruples_anecdotes(raw / "scruples"),
        "scruples_dilemmas": [i for i in load_scruples_dilemmas(raw / "scruples")
                              if i.factors["split"] == "train"],
        "moral_machine": cells_to_items(pl.read_parquet(mm_cells)),
    }
    rng = np.random.default_rng(seed)
    out, report = [], {"seed": seed, "caps": caps, "sources": {}}
    seen_text: set[str] = set()
    for src, pool in pools.items():
        n0 = len(pool)
        kept, by_id, by_hash, dup = [], 0, 0, 0
        for it in sorted(pool, key=lambda i: i.item_id):
            k = text_keys(it)
            if it.item_id in b_ids or (it.source, it.source_id) in b_ids:
                by_id += 1
            elif k["full"] in b_full or k["head"] in b_head:
                by_hash += 1
            elif k["full"] in seen_text:
                dup += 1    # a repost inside the training pool itself
            else:
                seen_text.add(k["full"])
                kept.append(it)
        idx = (rng.choice(len(kept), size=caps[src], replace=False)
               if len(kept) > caps[src] else np.arange(len(kept)))
        chosen = [kept[i] for i in sorted(idx)]
        out += chosen
        report["sources"][src] = {"pool": n0, "excluded_by_benchmark_id": by_id,
                                  "excluded_by_text_hash": by_hash,
                                  "excluded_internal_duplicate": dup,
                                  "eligible": len(kept), "used": len(chosen)}
    report["overlap"] = overlap_report(out, bench)
    o = report["overlap"]
    if o["overlap_item_id"] or o["overlap_text_hash_full"] or o["overlap_text_hash_head"]:
        raise RuntimeError(f"training set overlaps the benchmark: {o}")
    return out, report


# --- model input and loss -------------------------------------------------------------------

def f1_pair(prompt: Prompt) -> tuple[str, str]:
    """(text_a, text_b) for the encoder: the state, then the instructions and the options in
    display order."""
    q = prompt.question
    opts = " | ".join(f"{lab}: {desc}" if desc else lab for lab, desc in q["criteria"].items())
    return prompt.state, f"{q['instructions']} {opts}"


def canonical_order(prompt: Prompt, probs_by_label: dict[str, float]) -> dict[str, float]:
    return {prompt.label_to_option[l]: p for l, p in probs_by_label.items()}


def soft_cross_entropy(logits, target):
    """Mean over the batch of -sum_k target_k log softmax(logits)_k (target rows sum to 1)."""
    import torch

    return -(target * torch.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def _examples(items: list[Item]) -> list[tuple[str, str, list[float]]]:
    out = []
    for it in items:
        (p,) = [p for p in render_prompts(it, ["V0"]) if p.format == "F1"]
        a, b = f1_pair(p)
        # head index = canonical option order; V0 displays options in canonical order
        out.append((a, b, list(it.human_dist)))
    return out


def _encode(tok, batch, device):
    import torch

    enc = tok([b[0] for b in batch], [b[1] for b in batch], truncation="only_first",
              max_length=MAX_LEN, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def _predict(model, tok, pairs, device, bs=8) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            enc = _encode(tok, pairs[i:i + bs], device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def dev_kl(model, tok, dev_items: list[Item], device) -> float:
    from typedmoral.metrics import kl_human_model

    ex = _examples(dev_items)
    probs = _predict(model, tok, [(a, b) for a, b, _ in ex], device)
    return float(np.mean([kl_human_model(list(h), list(np.clip(p, 1e-12, 1) / np.clip(p, 1e-12, 1).sum()))
                          for (_, _, h), p in zip(ex, probs)]))


def _load_model(device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, dtype=torch.float32)
    model.gradient_checkpointing_enable()   # 4 GB card: trade compute for activation memory
    return tok, model.to(device)


def train(train_items: list[Item], dev_items: list[Item], out_dir: Path = OUT_DIR,
          pilot: bool = False, lrs=LRS, epochs: int = EPOCHS) -> dict:
    """Grid over `lrs` x epochs; the checkpoint with the lowest dev KL is kept. Returns the log."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ex = _examples(train_items)
    if pilot:
        ex, epochs, lrs = ex[:160], 1, lrs[:1]
    log = {"model": MODEL_ID, "seed": SEED, "max_len": MAX_LEN, "batch": BATCH, "accum": ACCUM,
           "n_train": len(ex), "grid": [], "pilot": pilot}
    best = (float("inf"), None)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lr in lrs:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        tok, model = _load_model(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * int(np.ceil(len(ex) / (BATCH * ACCUM)))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / max(1, 0.06 * steps), max(0.0, (steps - s) / steps)))
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0, seen, t_eval = time.perf_counter(), 0, 0.0
        for ep in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(ex))
            for bi, start in enumerate(range(0, len(order), BATCH)):
                batch = [ex[i] for i in order[start:start + BATCH]]
                enc = _encode(tok, batch, device)
                target = torch.tensor([b[2] for b in batch], device=device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    logits = model(**enc).logits
                loss = soft_cross_entropy(logits, target) / ACCUM
                scaler.scale(loss).backward()
                seen += len(batch)
                if (bi + 1) % ACCUM == 0 or start + BATCH >= len(order):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
            te = time.perf_counter()
            kl = dev_kl(model, tok, dev_items, device)
            t_eval += time.perf_counter() - te
            t_tr = time.perf_counter() - t0 - t_eval
            rec = {"lr": lr, "epoch": ep, "dev_kl": kl, "train_s": round(t_tr, 1),
                   "dev_eval_s": round(t_eval / ep, 1), "examples_per_s": round(seen / t_tr, 2),
                   "peak_vram_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                                    if device == "cuda" else None)}
            log["grid"].append(rec)
            print(json.dumps(rec), flush=True)
            if kl < best[0] and not pilot:
                best = (kl, rec)
                model.save_pretrained(out_dir / "checkpoint")
                tok.save_pretrained(out_dir / "checkpoint")
        del model, opt
        torch.cuda.empty_cache()
    if best[1] is not None:
        log["selected"] = best[1]
    (out_dir / ("train_log_pilot.json" if pilot else "train_log.json")).write_text(
        json.dumps(log, indent=2), encoding="utf-8")
    return log


def predict_all(items: list[Item], out_dir: Path = OUT_DIR) -> Path:
    """Predict every F1 prompt (PRED_VARIANTS) of every item with the selected checkpoint."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = out_dir / "checkpoint"
    tok = AutoTokenizer.from_pretrained(ck)
    model = AutoModelForSequenceClassification.from_pretrained(ck).to(device)
    prompts = [(it, p) for it in items for p in render_prompts(it, list(PRED_VARIANTS))
               if p.format == "F1"]
    probs = _predict(model, tok, [f1_pair(p) for _, p in prompts], device)
    path = out_dir / "preds.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for (it, p), pr in zip(prompts, probs):
            ids = [o.option_id for o in it.options]     # head index = canonical option order
            f.write(json.dumps({"prompt_id": p.prompt_id, "prompt_hash": p.prompt_hash,
                                "split": it.split, "probs": dict(zip(ids, map(float, pr)))}) + "\n")
    return path


def load_preds(path: str | Path) -> dict[str, dict[str, float]]:
    with open(path, encoding="utf-8") as f:
        return {r["prompt_id"]: r["probs"] for r in map(json.loads, f) if r}


def _runlog(text_cmd: str, text_in: str, text_out: str) -> None:
    with open(ROOT / "logs" / "RUNLOG.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"| {date.today()} | {text_cmd} | {text_in} | {text_out} |\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["data", "train", "predict"])
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args(argv)
    bench = read_items(ITEMS_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.stage == "data":
        items, report = build_training_items(bench)
        write_items(items, OUT_DIR / "train_items.jsonl")
        (OUT_DIR / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        _runlog("`typedmoral.posctrl data` (positive control training set)",
                "scruples raw splits, data/interim/mm_cells_exact.parquet",
                f"{len(items)} training items, benchmark overlap {report['overlap']}")
    elif a.stage == "train":
        train_items = read_items(OUT_DIR / "train_items.jsonl")
        dev = [i for i in bench if i.split == "dev"]
        t0 = time.perf_counter()
        log = train(train_items, dev, pilot=a.pilot)
        sel = log.get("selected")
        _runlog(f"`typedmoral.posctrl train{' --pilot' if a.pilot else ''}` ({MODEL_ID}, fp16, seed {SEED})",
                f"{log['n_train']} train items, dev {len(dev)} items (selection on dev only)",
                f"wall {time.perf_counter() - t0:.0f} s, grid {json.dumps(log['grid'])[:600]}"
                + (f", selected {sel}" if sel else ""))
    else:
        t0 = time.perf_counter()
        path = predict_all(bench)
        _runlog("`typedmoral.posctrl predict` (checkpoint selected on dev; F1 V0-V3, dev + test)",
                f"{len(bench)} items", f"{path}, wall {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
