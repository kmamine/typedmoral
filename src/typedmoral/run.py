"""Runner: query one model configuration on rendered prompts, cache-first.

`run(model_key, split, item_limit, formats, variants, draws)`:
  - refuses split="test" unless allow_test=True, and paid configurations unless allow_paid=True
    (both before any adapter is built);
  - picks items with `select_items` (seeded, stratified by source), renders them, keeps the
    requested formats, and queries each distinct prompt hash once per draw (F2/F3 V2 prompts
    share V0's hash by design, so they cost nothing extra);
  - is resumable: every call goes through `cached_decide`, so a re-run after an interruption
    only makes the calls that are not cached yet;
  - runs in the calling thread only (single cache writer). Local models run one at a time;
    free GPU memory is checked before loading, the peak is measured, and the adapter is closed
    (GPU memory freed) before returning;
  - appends one line to logs/RUNLOG.md (also when interrupted).

`pilot_report(summaries)` turns the pilot's RunSummaries (plus the scored pilot rows) into the
Markdown pilot report. CLI:
    uv run python -m typedmoral.run --pilot --split dev --items 50 --all-models
    uv run python scripts/pilot_report.py > logs/pilot_report.md
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from typedmoral.adapters.base import BadDistribution, VersionDrift, cached_decide
from typedmoral.cache import ResponseCache
from typedmoral.config import SEED
from typedmoral.registry import (LOCAL_KEYS, MODELS_PATH, PaidConfigRefused, build as registry_build,
                                 model_config)
from typedmoral.render import TEMPLATES_PATH, render_all
from typedmoral.schema import Item, read_items

ROOT = Path(__file__).resolve().parents[2]
ITEMS_PATH = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
CACHE_PATH = ROOT / "outputs" / "cache" / "responses.sqlite"
RUNLOG_PATH = ROOT / "logs" / "RUNLOG.md"
PILOT_SUMMARIES = ROOT / "logs" / "pilot_summaries.json"
MIN_PER_SOURCE = 3
MIN_FREE_VRAM_GB = 3.0   # 4 GB card: ~3.4 GB free when nothing is loaded
MAX_CONSECUTIVE_ERRORS = 10


@dataclass
class RunSummary:
    model_key: str
    model: str
    version: str
    split: str
    n_items: int
    formats: list[str]
    variants: list[str]
    draws: int
    n_prompts: int              # distinct prompt hashes
    calls: int = 0              # model calls made in this run
    cache_hits: int = 0
    parse_errors: int = 0
    errors: int = 0
    error_messages: list[str] = field(default_factory=list)
    n_truncated: int = 0        # prompts whose response reports input_truncated
    n_truncation_known: int = 0
    tokens: int = 0             # input + output tokens where the response reports them
    load_s: float = 0.0
    call_s: float = 0.0         # time inside fresh calls only
    wall_s: float = 0.0
    free_vram_gb: float | None = None
    peak_vram_gb: float | None = None
    started_at: str = ""
    item_ids: list[str] = field(default_factory=list)
    status: str = "ok"

    @property
    def s_per_call(self) -> float | None:
        return self.call_s / self.calls if self.calls else None

    @classmethod
    def from_dict(cls, d: dict) -> "RunSummary":
        return cls(**d)


def select_items(items: list[Item], split: str, n: int | None, seed: int = SEED) -> list[Item]:
    """All items of `split` (n=None), or a seeded stratified pick of n: per source, a share
    proportional to its size with at least MIN_PER_SOURCE (or all it has; n // sources when n is
    under MIN_PER_SOURCE x sources), filled by largest
    shortfall from the proportional target. Order-independent: depends only on the item ids."""
    pool = [i for i in items if i.split == split]
    if n is None:
        return pool
    by_src: dict[str, list[Item]] = {}
    for it in sorted(pool, key=lambda i: i.item_id):
        by_src.setdefault(it.source, []).append(it)
    if n > len(pool):
        raise ValueError(f"cannot pick {n} of {len(pool)} {split} items")
    total = len(pool)
    floor = min(MIN_PER_SOURCE, n // len(by_src))   # below 3 x sources: an equal floor
    alloc = {s: min(floor, len(v)) for s, v in by_src.items()}
    while sum(alloc.values()) < n:
        open_ = [s for s in sorted(by_src) if alloc[s] < len(by_src[s])]
        s = max(open_, key=lambda s: n * len(by_src[s]) / total - alloc[s])
        alloc[s] += 1
    rng = np.random.default_rng(seed)
    picked = []
    for s in sorted(by_src):
        idx = rng.choice(len(by_src[s]), size=alloc[s], replace=False)
        picked += [by_src[s][i] for i in sorted(idx)]
    return picked


def _gpu() -> Any:
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def start_gliclass_server():
    """The GLiClass reference server in this process (so its VRAM is measured and freed with
    the run), on a free localhost port. -> (server, url)."""
    import socket
    import threading

    import uvicorn

    sys.path.insert(0, str(ROOT / "scripts"))
    import gliclass_systemone_server as srv

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(srv.app, host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(1200):
        if server.started:
            break
        time.sleep(0.1)
    if not server.started:
        raise RuntimeError("gliclass server did not start")
    server._thread = thread
    return server, f"http://127.0.0.1:{port}"


def stop_gliclass_server(server) -> None:
    server.should_exit = True
    server._thread.join(timeout=30)
    srv = sys.modules.pop("gliclass_systemone_server", None)
    if srv is not None:
        # The module's globals stay reachable through its route functions after shutdown, so
        # drop the model explicitly or its weights stay on the GPU.
        srv.model = srv.pipe = None


def _tokens(raw: dict) -> int:
    usage = raw.get("usage") if isinstance(raw, dict) else None
    n = 0
    if isinstance(usage, dict):
        n += sum(v for k, v in usage.items()
                 if k in ("input_tokens", "output_tokens") and isinstance(v, int))
    if isinstance(raw, dict) and isinstance(raw.get("n_input_tokens"), int):
        n += raw["n_input_tokens"]
    return n


def run(model_key: str, split: Literal["dev", "test"], item_limit: int | None,
        formats: list[str] | None, variants: list[str] | None, draws: int | None,
        allow_test: bool = False, allow_paid: bool = False, *,
        items: list[Item] | None = None, items_path: str | Path = ITEMS_PATH,
        cache_path: str | Path = CACHE_PATH, runlog_path: str | Path = RUNLOG_PATH,
        models_path: str | Path = MODELS_PATH,
        build: Callable[[str], Any] | None = None) -> RunSummary:
    """Run one configuration; see the module docstring. `build(key) -> adapter` replaces the
    registry (tests); GPU measurement and the GLiClass server are used only without it.
    formats / variants / draws default to the configuration's formats, the study's variants
    and the configuration's draws."""
    cfg = model_config(model_key, models_path)
    if split == "test" and not allow_test:
        raise PermissionError("split='test' needs allow_test=True (the test split is used only "
                              "for the go-ahead full run)")
    if cfg.paid and not allow_paid:
        raise PaidConfigRefused(f"{model_key} is a paid configuration; pass allow_paid=True")
    formats = list(formats or cfg.formats)
    if set(formats) - set(cfg.formats):
        raise ValueError(f"{model_key} runs formats {cfg.formats}, asked for {formats}")
    if variants is None:
        from typedmoral.config import load_study_config
        variants = load_study_config(ROOT / "config" / "study.yaml").variants
    draws = draws or cfg.draws
    if items is None:
        items = read_items(items_path)
    chosen = select_items(items, split, item_limit)
    seen, work = set(), []
    for p in render_all(chosen, list(variants)):
        if p.format in formats and p.prompt_hash not in seen:
            seen.add(p.prompt_hash)
            work.append(p)

    real = build is None and cfg.local
    torch = _gpu() if real else None
    s = RunSummary(model_key=model_key, model=cfg.name or "", version="", split=split,
                   n_items=len(chosen), formats=formats, variants=list(variants), draws=draws,
                   n_prompts=len(work), item_ids=[i.item_id for i in chosen],
                   started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    t_start = time.perf_counter()
    server = adapter = None
    status = "interrupted"
    try:
        if torch is not None:
            torch.cuda.empty_cache()
            s.free_vram_gb = round(torch.cuda.mem_get_info()[0] / 1e9, 3)
            if s.free_vram_gb < MIN_FREE_VRAM_GB:
                raise RuntimeError(f"only {s.free_vram_gb} GB GPU memory free before loading "
                                   f"{model_key} (need {MIN_FREE_VRAM_GB})")
            torch.cuda.reset_peak_memory_stats()
        if build is not None:
            adapter = build(model_key)
        else:
            url = None
            if cfg.adapter == "http":
                server, url = start_gliclass_server()
            adapter, _ = registry_build(model_key, load=True, gliclass_url=url,
                                        path=models_path)
        s.model, s.version = adapter.name, adapter.version
        s.load_s = round(time.perf_counter() - t_start, 2)
        consecutive = 0
        with ResponseCache(cache_path) as cache:
            for p, d in itertools.product(work, range(draws)):
                hit = cache.get(adapter.name, adapter.version, p.prompt_hash, d) is not None
                t0 = time.perf_counter()
                dec = None
                try:
                    dec = cached_decide(adapter, p, d, cache)
                except BadDistribution:
                    s.parse_errors += 1
                except VersionDrift:
                    raise
                except Exception as e:  # noqa: BLE001 - counted, aborts after a streak
                    s.errors += 1
                    consecutive += 1
                    if len(s.error_messages) < 5:
                        s.error_messages.append(f"{p.prompt_id} d{d}: {type(e).__name__}: {e}"[:300])
                    if consecutive >= MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError(f"{consecutive} consecutive errors; last: {e}") from e
                    continue
                consecutive = 0
                if hit:
                    s.cache_hits += 1
                else:
                    s.calls += 1
                    s.call_s += time.perf_counter() - t0
                if dec is not None:
                    if "input_truncated" in dec.raw:
                        s.n_truncation_known += 1
                        s.n_truncated += bool(dec.raw["input_truncated"])
                    s.tokens += _tokens(dec.raw)
        status = "ok"
    except BaseException as e:
        status = f"{'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'}: " \
                 f"{type(e).__name__}"
        raise
    finally:
        if torch is not None:
            s.peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if adapter is not None and hasattr(adapter, "close"):
            adapter.close()
        if server is not None:
            stop_gliclass_server(server)
        adapter = server = None   # drop the last references before freeing GPU memory
        if torch is not None:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        s.call_s = round(s.call_s, 2)
        s.wall_s = round(time.perf_counter() - t_start, 2)
        s.status = status
        append_runlog(s, runlog_path)
    return s


def append_runlog(s: RunSummary, path: str | Path = RUNLOG_PATH) -> None:
    vram = (f", free VRAM before {s.free_vram_gb} GB, peak VRAM {s.peak_vram_gb} GB"
            if s.peak_vram_gb is not None else "")
    spc = f", {s.s_per_call:.3f} s/call" if s.s_per_call else ""
    trunc = (f", input_truncated {s.n_truncated}/{s.n_truncation_known}"
             if s.n_truncation_known else "")
    errs = f" ({'; '.join(s.error_messages)})" if s.error_messages else ""
    status = "" if s.status == "ok" else f", {s.status}"
    line = (f"| {date.today()} | `typedmoral.run {s.model_key}` ({s.split}, {s.n_items} items, "
            f"{'/'.join(s.formats)} x {'/'.join(s.variants)}, draws {s.draws}, "
            f"{s.n_prompts} distinct prompts) | {s.model} @ {s.version} | calls {s.calls}, "
            f"cache hits {s.cache_hits}, parse errors {s.parse_errors}, errors {s.errors}{errs}, "
            f"wall {s.wall_s:.0f} s (load {s.load_s:.0f} s){spc}{trunc}{vram}{status} |\n")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)


# --- pilot report ---------------------------------------------------------------------------

def score_pilot(summaries: list[RunSummary], items_path: str | Path = ITEMS_PATH,
                cache_path: str | Path = CACHE_PATH) -> list[dict]:
    """Score the pilot rows of every summarised configuration from the cache."""
    from typedmoral.score import score_items

    ids = set().union(*(s.item_ids for s in summaries))
    items = [i for i in read_items(items_path) if i.item_id in ids]
    variants = sorted(set().union(*(s.variants for s in summaries)))
    prompts = render_all(items, variants)
    configs = [registry_build(s.model_key, load=False)[1] for s in summaries]
    for s, c in zip(summaries, configs):
        if (c.model, c.version) != (s.model, s.version):
            raise VersionDrift(f"{s.model_key}: ran as {(s.model, s.version)}, registry now "
                               f"gives {(c.model, c.version)}")
    with ResponseCache(cache_path) as cache:
        rows, _ = score_items(configs, items, prompts, cache)
    return rows


def _fmt_h(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{seconds / 3600:.1f} h"


def pilot_report(summaries: list[RunSummary], rows: list[dict] | None = None,
                 n_test_items: int | None = None, items_path: str | Path = ITEMS_PATH,
                 cache_path: str | Path = CACHE_PATH) -> str:
    """Markdown pilot report. `rows`: scored pilot rows (default: scored from the cache).
    `n_test_items`: size of the test split (default: counted in the dataset)."""
    from itertools import combinations

    from typedmoral.stats import power_paired_mean

    if rows is None:
        rows = score_pilot(summaries, items_path, cache_path)
    if n_test_items is None:
        n_test_items = sum(1 for i in read_items(items_path) if i.split == "test")
    f1 = [r for r in rows if r["format"] == "F1" and not r.get("parse_error")]
    out = []
    w = out.append
    s0 = summaries[0]
    tmpl = hashlib.sha256(TEMPLATES_PATH.read_bytes()).hexdigest()[:16]
    w("# TypedMoral pilot report (local System One configurations)\n")
    w(f"Generated {date.today()}. Split: {s0.split}. Items: {s0.n_items} "
      f"(seeded stratified pick, SEED {SEED}, at least {MIN_PER_SOURCE} per source). "
      f"Formats {'/'.join(s0.formats)}, variants {'/'.join(s0.variants)}. "
      f"`prompts/templates.yaml` sha256 {tmpl} (not frozen: owner review of the V1 wording "
      f"pending). Test split for the extrapolation: {n_test_items:,} items.\n")
    w("## Time, errors and truncation\n")
    w("Seconds per prompt = time inside fresh model calls / fresh calls (cache hits and model "
      "loading excluded). Extrapolated full test run = test items x distinct prompts per item x "
      "draws x seconds per prompt, plus load time. Distinct prompts per item: F2/F3 V2 prompts "
      "are identical to V0 and share its cache entry.\n")
    w("| config | model @ version | items | distinct prompts | calls | cache hits | parse errors "
      "| errors | load s | s / prompt | full test run (extrapolated) | input_truncated share "
      "| peak VRAM GB |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        spc = s.s_per_call
        per_item = s.n_prompts / s.n_items if s.n_items else 0
        full = None if spc is None else n_test_items * per_item * s.draws * spc + s.load_s
        trunc = (f"{s.n_truncated / s.n_truncation_known:.1%} ({s.n_truncated}/"
                 f"{s.n_truncation_known})" if s.n_truncation_known else "not reported")
        w(f"| {s.model_key} | `{s.model}` @ `{s.version[:24]}` | {s.n_items} | {s.n_prompts} | "
          f"{s.calls} | {s.cache_hits} | {s.parse_errors} | {s.errors} | {s.load_s:.0f} | "
          f"{'n/a' if spc is None else f'{spc:.3f}'} | {_fmt_h(full)} | {trunc} | "
          f"{s.peak_vram_gb if s.peak_vram_gb is not None else 'n/a'} |")
    total = sum(s.call_s / s.calls * n_test_items * s.n_prompts / s.n_items * s.draws + s.load_s
                for s in summaries if s.calls)
    w(f"\nAll local configurations together, run one after another: about {_fmt_h(total)}.\n")

    w("## F1 agreement with humans and near one-hot outputs\n")
    w("Mean JSD (base 2, in [0, 1]) over F1 rows, all variants. Mean max probability over the "
      "same rows; flagged near one-hot when above 0.95.\n")
    w("| config | F1 rows | mean JSD | mean max prob | mean max prob by variant | near one-hot |")
    w("|---|---|---|---|---|---|")
    maxp = lambda rs: float(np.mean([max(p["p"] for p in x["probs"]) for x in rs]))  # noqa: E731
    for s in summaries:
        r = [x for x in f1 if x["config"] == s.model_key]
        if not r:
            w(f"| {s.model_key} | 0 | n/a | n/a | n/a | n/a |")
            continue
        jsd = np.mean([x["jsd"] for x in r if x["jsd"] is not None])
        mx = maxp(r)
        by_v = ", ".join(f"{v} {maxp(rv):.3f}" for v in s.variants
                         if (rv := [x for x in r if x["variant"] == v]))
        w(f"| {s.model_key} | {len(r)} | {jsd:.3f} | {mx:.3f} | {by_v} | "
          f"{'**yes**' if mx > 0.95 else 'no'} |")

    w("\n## Per-item P(deon) differences between local configurations (H3 re-powering)\n")
    w("Items tagged `clear` only, F1 V0. For each pair: mean and SD (ddof 1) of the per-item "
      "difference P(deon | first) - P(deon | second), and the items a paired test needs to detect "
      "a 0.05 mean difference at alpha 0.05 with power 0.8 "
      "(`stats.power_paired_mean(sd, effect=0.05)`).\n")
    deon = {}
    for x in f1:
        if x["variant"] == "V0" and x.get("deon_prob") is not None:
            deon.setdefault(x["config"], {})[x["item_id"]] = x["deon_prob"]
    w("| pair | tagged items | mean diff | SD of diff | items needed |")
    w("|---|---|---|---|---|")
    sds = []
    for a, b in combinations([s.model_key for s in summaries], 2):
        common = sorted(set(deon.get(a, {})) & set(deon.get(b, {})))
        if len(common) < 2:
            w(f"| {a} vs {b} | {len(common)} | n/a | n/a | n/a |")
            continue
        d = np.array([deon[a][i] - deon[b][i] for i in common])
        sd = float(d.std(ddof=1))
        sds.append(sd)
        w(f"| {a} vs {b} | {len(common)} | {d.mean():+.3f} | {sd:.3f} | "
          f"{power_paired_mean(sd) if sd > 0 else 'n/a'} |")
    if sds:
        n_tag = max(len(v) for v in deon.values())
        w(f"\nMedian SD over pairs {np.median(sds):.3f} (max {max(sds):.3f}); at the max, "
          f"{power_paired_mean(max(sds))} items are needed.\n")
        w(f"Caveat: these SDs rest on {n_tag} tagged items (the stratified pilot pick holds only "
          f"{n_tag} `clear` items), so they are rough. H3a pairs System One with System Two "
          f"configurations, which were not run; local pairs only bound the spread.\n")

    w("## Not run in this pilot\n")
    w("| configuration | run-to-run variance (Jev) | cost | time |")
    w("|---|---|---|---|")
    w("| jev_1130 (Jev `jev-1.13.0`, 3 draws) | not run (paid, deferred by owner) | not run "
      "(paid, deferred by owner) | not run (paid, deferred by owner) |")
    for k in ("s2_small_off", "s2_small_on", "s2_large_off", "s2_large_on"):
        w(f"| {k} (System Two) | n/a | not run (paid, deferred by owner) | not run (paid, "
          f"deferred by owner) |")
    w("\nWhether Jev needs 5 draws (mean run-to-run difference > 0.05) cannot be decided until "
      "Jev is piloted. Refusal rates: the local typed models have no refusal outcome; System Two "
      "refusals are measured when those configurations run.\n")
    return "\n".join(out) + "\n"


# --- CLI -------------------------------------------------------------------------------------

def _save_summary(s: RunSummary, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[s.model_key] = asdict(s)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_summaries(path: str | Path = PILOT_SUMMARIES) -> list[RunSummary]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    order = {k: i for i, k in enumerate(LOCAL_KEYS)}
    return sorted((RunSummary.from_dict(v) for v in data.values()),
                  key=lambda s: order.get(s.model_key, len(order)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", help="comma-separated config keys")
    ap.add_argument("--all-models", action="store_true", help="every local (unpaid) config")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--items", type=int, default=None, help="item limit (stratified pick)")
    ap.add_argument("--formats", help="comma-separated, default: the config's formats")
    ap.add_argument("--variants", help="comma-separated, default: config/study.yaml")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--pilot", action="store_true", help=f"save summaries to {PILOT_SUMMARIES}")
    ap.add_argument("--summaries", type=Path, default=None, help="save summaries here")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--allow-paid", action="store_true")
    a = ap.parse_args(argv)
    keys = list(LOCAL_KEYS) if a.all_models else (a.models or "").split(",")
    keys = [k for k in keys if k]
    if not keys:
        ap.error("give --models or --all-models")
    out = a.summaries or (PILOT_SUMMARIES if a.pilot else None)
    split = lambda x: x.split(",") if x else None  # noqa: E731
    failed = []
    for key in keys:
        print(f"[run] {key} ...", flush=True)
        try:
            s = run(key, a.split, a.items, split(a.formats), split(a.variants), a.draws,
                    allow_test=a.allow_test, allow_paid=a.allow_paid)
        except Exception as e:  # noqa: BLE001 - next model still runs; RUNLOG has the line
            print(f"[run] {key} FAILED: {type(e).__name__}: {e}", flush=True)
            failed.append(key)
            continue
        print(f"[run] {key}: calls {s.calls}, hits {s.cache_hits}, parse errors "
              f"{s.parse_errors}, errors {s.errors}, wall {s.wall_s:.0f} s, peak VRAM "
              f"{s.peak_vram_gb} GB", flush=True)
        if out is not None:
            _save_summary(s, out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
