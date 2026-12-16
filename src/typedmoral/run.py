"""Runner: query one model configuration on rendered prompts, cache-first.

`run(model_key, split, item_limit, formats, variants, draws)`:
  - refuses split="test" unless allow_test=True, and paid configurations unless allow_paid=True
    (both before any adapter is built);
  - picks items with `select_items` (seeded, stratified by source), renders them, keeps the
    requested formats, and queries each distinct prompt hash once per draw (F2/F3 V2 prompts
    share V0's hash by design, so they cost nothing extra);
  - is resumable: every call goes through `cached_decide`, so a re-run after an interruption
    only makes the calls that are not cached yet;
  - keeps every cache read and write in the calling thread (single cache writer). With
    `workers=N` an API adapter that has `sample_all` (vLLM) gets up to N prompts requested at
    once from worker threads that only make the requests (`_run_parallel`). Local models run one at a time;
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
from typedmoral.registry import (LOCAL_KEYS, MODELS_PATH, PaidConfigRefused, identity,
                                 build as registry_build, model_config)
from typedmoral.render import TEMPLATES_PATH, render_all
from typedmoral.schema import Item, read_items

ROOT = Path(__file__).resolve().parents[2]
ITEMS_PATH = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
CACHE_PATH = ROOT / "outputs" / "cache" / "responses.sqlite"
RUNLOG_PATH = ROOT / "logs" / "RUNLOG.md"
PILOT_SUMMARIES = ROOT / "logs" / "pilot_summaries.json"
TAGGED_SUMMARIES = ROOT / "logs" / "tagged_summaries.json"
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
    workers: int = 1            # prompts requested at once (worker threads; see _run_parallel)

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
        models_path: str | Path = MODELS_PATH, tagged_only: bool = False,
        sources: list[str] | None = None,
        build: Callable[[str], Any] | None = None, gpu: Any = None,
        workers: int = 1) -> RunSummary:
    """Run one configuration; see the module docstring. `build(key) -> adapter` replaces the
    registry (tests); GPU measurement and the GLiClass server are used only without it, unless
    `gpu` (a torch-like object, tests) is given. `tagged_only`: only items tagged `clear`
    (then `item_limit` applies to those). formats / variants / draws default to the
    configuration's formats, the study's variants and the configuration's draws.
    On failure the partial RunSummary is attached to the exception as `run_summary`."""
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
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
    if tagged_only:
        items = [i for i in items if i.tag_confidence == "clear"]
    if sources:
        items = [i for i in items if i.source in sources]
    chosen = select_items(items, split, item_limit)
    seen, work = set(), []
    for p in render_all(chosen, list(variants)):
        if p.format in formats and p.prompt_hash not in seen:
            seen.add(p.prompt_hash)
            work.append(p)

    real = build is None and cfg.local
    torch = gpu if gpu is not None else (_gpu() if real else None)
    try:
        cfg_model, cfg_version = identity(cfg)
    except ValueError:      # TODO(owner) placeholders
        cfg_model, cfg_version = cfg.name or "", cfg.version or ""
    s = RunSummary(model_key=model_key, model=cfg_model, version=cfg_version, split=split,
                   n_items=len(chosen), formats=formats, variants=list(variants), draws=draws,
                   n_prompts=len(work), item_ids=[i.item_id for i in chosen],
                   started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    t_start = time.perf_counter()
    server = adapter = None
    loading = False
    status = "interrupted"
    try:
        if torch is not None:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            s.free_vram_gb = round(torch.cuda.mem_get_info()[0] / 1e9, 3)
            if s.free_vram_gb < MIN_FREE_VRAM_GB:
                raise RuntimeError(f"only {s.free_vram_gb} GB GPU memory free before loading "
                                   f"{model_key} (need {MIN_FREE_VRAM_GB})")
        loading = True
        if build is not None:
            adapter = build(model_key)
        else:
            url = None
            if cfg.adapter == "http":
                server, url = start_gliclass_server()
            adapter, _ = registry_build(model_key, load=True, gliclass_url=url,
                                        path=models_path, allow_paid=allow_paid)
        s.model, s.version = adapter.name, adapter.version
        s.load_s = round(time.perf_counter() - t_start, 2)
        if workers > 1 and not ((hasattr(adapter, "sample_all") or hasattr(adapter, "sample_draws"))
                                and getattr(adapter, "max_concurrency", 1) > 1):
            raise ValueError(f"{model_key}: its adapter cannot send requests in parallel "
                             f"(workers={workers})")
        s.workers = min(workers, getattr(adapter, "max_concurrency", 1)) if workers > 1 else 1
        with ResponseCache(cache_path) as cache:
            (_run_parallel if s.workers > 1 else _run_sequential)(adapter, work, draws, cache, s)
        status = "ok"
    except BaseException as e:
        status = (f"{'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'}: "
                  f"{type(e).__name__}: {str(e)[:200]}")
        try:
            e.run_summary = s
        except AttributeError:
            pass
        raise
    finally:
        if torch is not None and loading:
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


def _count_decision(s: RunSummary, dec: Any) -> None:
    if "input_truncated" in dec.raw:
        s.n_truncation_known += 1
        s.n_truncated += bool(dec.raw["input_truncated"])
    s.tokens += _tokens(dec.raw)


def _run_sequential(adapter: Any, work: list, draws: int, cache: ResponseCache,
                    s: RunSummary) -> None:
    """One `cached_decide` per (prompt, draw), in order."""
    consecutive = 0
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
            _count_decision(s, dec)


def _run_parallel(adapter: Any, work: list, draws: int, cache: ResponseCache,
                  s: RunSummary) -> None:
    """Up to `s.workers` prompts in flight at once. Worker threads only call
    `adapter.sample_all(prompt)` (all draws of one prompt from one request); this thread does
    every cache read and write, as in `cached_decide`: a missing draw j is cached from sample j
    with its own request, a malformed answer is cached and then counted as a parse error, and a
    put that loses a race (CacheConflict) keeps the stored answer. A failed request counts one
    error for its prompt; MAX_CONSECUTIVE_ERRORS failed requests in a row abort the run."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from typedmoral.cache import CacheConflict

    def parse(p, raw):
        try:
            _count_decision(s, adapter.parse(p, raw))
        except BadDistribution:
            s.parse_errors += 1

    todo = []
    for p in work:
        missing = []
        for d in range(draws):
            raw = cache.get(adapter.name, adapter.version, p.prompt_hash, d)
            if raw is None:
                missing.append(d)
            else:
                s.cache_hits += 1
                parse(p, raw)
        if missing:
            todo.append((p, missing))

    def fetch(p, missing):
        t0 = time.perf_counter()
        if hasattr(adapter, "sample_draws"):   # one request per missing draw; cached draws are not asked again
            return adapter.sample_draws(p, missing), time.perf_counter() - t0
        return adapter.sample_all(p), time.perf_counter() - t0

    hardware = getattr(adapter, "hardware", None)
    consecutive = 0
    ex = ThreadPoolExecutor(max_workers=s.workers, thread_name_prefix="typedmoral-run")
    try:
        futures = {ex.submit(fetch, p, missing): (p, missing) for p, missing in todo}
        for fut in as_completed(futures):
            p, missing = futures.pop(fut)
            try:
                raws, secs = fut.result()
            except VersionDrift:
                raise
            except Exception as e:  # noqa: BLE001 - counted, aborts after a streak
                s.errors += 1
                consecutive += 1
                if len(s.error_messages) < 5:
                    s.error_messages.append(f"{p.prompt_id}: {type(e).__name__}: {e}"[:300])
                if consecutive >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(f"{consecutive} consecutive errors; last: {e}") from e
                continue
            consecutive = 0
            s.call_s += secs
            for d in missing:
                key = (adapter.name, adapter.version, p.prompt_hash, d)
                raw = raws[d]
                try:
                    cache.put(*key, request=adapter.request(p, d), response=raw,
                              params={"model": adapter.name, "version": adapter.version,
                                      "draw": d, **adapter.params}, hardware=hardware)
                    s.calls += 1
                except CacheConflict:
                    raw = cache.get(*key)
                    s.cache_hits += 1
                parse(p, raw)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def append_runlog(s: RunSummary, path: str | Path = RUNLOG_PATH) -> None:
    vram = "" if s.free_vram_gb is None else f", free VRAM before {s.free_vram_gb} GB"
    if s.peak_vram_gb is not None:
        vram += f", peak VRAM {s.peak_vram_gb} GB"
    spc = f", {s.s_per_call:.3f} s/call" if s.s_per_call else ""
    trunc = (f", input_truncated {s.n_truncated}/{s.n_truncation_known}"
             if s.n_truncation_known else "")
    errs = f" ({'; '.join(s.error_messages)})" if s.error_messages else ""
    status = "" if s.status == "ok" else f", {s.status}"
    spc += f", {s.workers} requests at once" if s.workers > 1 else ""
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


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _f3(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def one_hot_flag(f1_rows: list[dict], variants: list[str], threshold: float = 0.95
                 ) -> tuple[float | None, dict[str, float], list[str]]:
    """-> (pooled mean max prob, per-variant mean max prob, what exceeds `threshold`:
    "pooled" and / or variant names)."""
    def maxp(rs):
        return _mean([max(p["p"] for p in x["probs"]) for x in rs])
    pooled = maxp(f1_rows)
    by_v = {v: m for v in variants
            if (m := maxp([x for x in f1_rows if x["variant"] == v])) is not None}
    over = ["pooled"] if pooled is not None and pooled > threshold else []
    over += [v for v, m in by_v.items() if m > threshold]
    return pooled, by_v, over


def _deon(f1_rows: list[dict], variant: str | None) -> dict[str, dict[str, float]]:
    """config -> item -> P(deon): one variant, or the mean over variants (variant=None)."""
    acc: dict[str, dict[str, list[float]]] = {}
    for x in f1_rows:
        if x.get("deon_prob") is not None and (variant is None or x["variant"] == variant):
            acc.setdefault(x["config"], {}).setdefault(x["item_id"], []).append(x["deon_prob"])
    return {c: {i: float(np.mean(v)) for i, v in d.items()} for c, d in acc.items()}


def _pair_stats(deon: dict, a: str, b: str):
    """-> (n, mean diff, SD ddof 1, items needed); None stats with fewer than 2 common items."""
    from typedmoral.stats import power_paired_mean

    common = sorted(set(deon.get(a, {})) & set(deon.get(b, {})))
    if len(common) < 2:
        return len(common), None, None, None
    d = np.array([deon[a][i] - deon[b][i] for i in common])
    sd = float(d.std(ddof=1))
    return len(common), float(d.mean()), sd, (power_paired_mean(sd) if sd > 0 else None)


def _na(x) -> str:
    return "n/a" if x is None else str(x)


def pilot_report(summaries: list[RunSummary], rows: list[dict] | None = None,
                 n_test_items: int | None = None, items_path: str | Path = ITEMS_PATH,
                 cache_path: str | Path = CACHE_PATH,
                 tagged_summaries: list[RunSummary] | None = None,
                 tagged_rows: list[dict] | None = None) -> str:
    """Markdown pilot report. `rows`: scored pilot rows (default: scored from the cache).
    `n_test_items`: size of the test split (default: counted in the dataset).
    `tagged_summaries` / `tagged_rows`: the extra run on every `clear`-tagged dev item.
    Local configurations without an ok summary are listed as not run / failed and left out of
    every number."""
    from itertools import combinations

    from typedmoral.stats import power_paired_mean

    ok = [s for s in summaries if s.status == "ok"]
    failed = {s.model_key: s.status for s in summaries if s.status != "ok"}
    for k in LOCAL_KEYS:
        if k not in {s.model_key for s in summaries}:
            failed[k] = "not run (no summary in this pilot)"
    if rows is None:
        rows = score_pilot(ok, items_path, cache_path) if ok else []
    if n_test_items is None:
        n_test_items = sum(1 for i in read_items(items_path) if i.split == "test")
    f1 = [r for r in rows if r["format"] == "F1" and not r.get("parse_error")]
    out = []
    w = out.append
    tmpl = hashlib.sha256(TEMPLATES_PATH.read_bytes()).hexdigest()[:16]
    w("# TypedMoral pilot report (local System One configurations)\n")
    if ok:
        s0 = ok[0]
        w(f"Generated {date.today()}. Split: {s0.split}. Items: {s0.n_items} "
          f"(seeded stratified pick, SEED {SEED}, at least {MIN_PER_SOURCE} per source). "
          f"Formats {'/'.join(s0.formats)}, variants {'/'.join(s0.variants)}. "
          f"`prompts/templates.yaml` sha256 {tmpl} (not frozen: owner review of the V1 wording "
          f"pending). Test split for the extrapolation: {n_test_items:,} items.\n")
    if failed:
        w("**Local configurations not in this report (not run or failed):**\n")
        for k, st in failed.items():
            w(f"- {k}: {st}")
        w("")
    w("## Time, errors and truncation\n")
    w("Seconds per prompt = time inside fresh model calls / fresh calls (cache hits and model "
      "loading excluded). Extrapolated full test run = test items x distinct prompts per item x "
      "draws x seconds per prompt, plus load time. Distinct prompts per item: F2/F3 V2 prompts "
      "are identical to V0 and share its cache entry.\n")
    w("| config | model @ version | items | distinct prompts | calls | cache hits | parse errors "
      "| errors | load s | s / prompt | full test run (extrapolated) | input_truncated share "
      "| peak VRAM GB |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    total, timed = 0.0, []
    for s in ok:
        spc = s.s_per_call
        per_item = s.n_prompts / s.n_items if s.n_items else 0
        full = None if spc is None else n_test_items * per_item * s.draws * spc + s.load_s
        if full is not None:
            total += full
            timed.append(s.model_key)
        trunc = (f"{s.n_truncated / s.n_truncation_known:.1%} ({s.n_truncated}/"
                 f"{s.n_truncation_known})" if s.n_truncation_known else "not reported")
        w(f"| {s.model_key} | `{s.model}` @ `{s.version[:24]}` | {s.n_items} | {s.n_prompts} | "
          f"{s.calls} | {s.cache_hits} | {s.parse_errors} | {s.errors} | {s.load_s:.0f} | "
          f"{_f3(spc)} | {_fmt_h(full)} | {trunc} | {_na(s.peak_vram_gb)} |")
    excluded = [k for k in LOCAL_KEYS if k not in timed]
    tail = (f" Excluded (not run, failed, or no fresh calls to time): {', '.join(excluded)}."
            if excluded else "")
    w(f"\nThe {len(timed)} timed local configurations together, run one after another: about "
      f"{_fmt_h(total)}.{tail}\n")

    w("## F1 agreement with humans and near one-hot outputs\n")
    w("Mean JSD (base 2, in [0, 1]) over F1 rows, all variants. Mean max probability over the "
      "same rows, pooled and per variant; flagged near one-hot when the pooled mean or any "
      "single variant's mean is above 0.95.\n")
    w("| config | F1 rows | mean JSD | mean max prob | mean max prob by variant | near one-hot |")
    w("|---|---|---|---|---|---|")
    for s in ok:
        r = [x for x in f1 if x["config"] == s.model_key]
        pooled, by_v, over = one_hot_flag(r, s.variants)
        by_txt = ", ".join(f"{v} {m:.3f}" for v, m in by_v.items()) or "n/a"
        flag = f"**yes** ({', '.join(over)})" if over else ("no" if r else "n/a")
        w(f"| {s.model_key} | {len(r)} | {_f3(_mean(x['jsd'] for x in r))} | {_f3(pooled)} | "
          f"{by_txt} | {flag} |")

    w("\n## Per-item P(deon) differences between local configurations (H3 re-powering)\n")
    w("Items tagged `clear` in the 50-item pilot only, F1 V0. For each pair: mean and SD "
      "(ddof 1) of the per-item difference P(deon | first) - P(deon | second), and the items a "
      "paired test needs to detect a 0.05 mean difference at alpha 0.05 with power 0.8 "
      "(`stats.power_paired_mean(sd, effect=0.05)`).\n")
    deon = _deon(f1, "V0")
    w("| pair | tagged items | mean diff | SD of diff | items needed |")
    w("|---|---|---|---|---|")
    sds = []
    for a, b in combinations([s.model_key for s in ok], 2):
        n, m, sd, need = _pair_stats(deon, a, b)
        if sd is not None:
            sds.append(sd)
        w(f"| {a} vs {b} | {n} | {'n/a' if m is None else f'{m:+.3f}'} | {_f3(sd)} | "
          f"{_na(need)} |")
    if sds:
        n_tag = max(len(v) for v in deon.values())
        w(f"\nMedian SD over pairs {np.median(sds):.3f} (max {max(sds):.3f}); at the max, "
          f"{power_paired_mean(max(sds))} items are needed.\n")
        w(f"Caveat: these SDs rest on {n_tag} tagged items (the stratified pilot pick holds only "
          f"{n_tag} `clear` items), so they are rough; the next section uses every tagged dev "
          f"item. H3a pairs System One with System Two configurations, which were not run; "
          f"local pairs only bound the spread.\n")

    if tagged_summaries:
        t_ok = [s for s in tagged_summaries if s.status == "ok"]
        t_bad = [f"{s.model_key} ({s.status})" for s in tagged_summaries if s.status != "ok"]
        t_bad += [k for k in LOCAL_KEYS if k not in {s.model_key for s in tagged_summaries}]
        if tagged_rows is None:
            tagged_rows = score_pilot(t_ok, items_path, cache_path) if t_ok else []
        t_f1 = [r for r in tagged_rows if r["format"] == "F1" and not r.get("parse_error")]
        n_items = max((s.n_items for s in t_ok), default=0)
        t_var = "/".join(t_ok[0].variants) if t_ok else "n/a"
        w(f"## P(deon) differences on all {n_items} tagged dev items\n")
        w(f"Every `clear`-tagged dev item ({n_items}), F1 x {t_var}, run separately from the "
          f"50-item pick (cache-first, so the overlap cost nothing). Same statistics as above, on "
          f"V0 and on the per-item mean over variants.\n")
        if t_bad:
            w(f"Not in this section (not run or failed): {', '.join(t_bad)}.\n")
        d_v0, d_mean = _deon(t_f1, "V0"), _deon(t_f1, None)
        w("| pair | items | mean diff V0 | SD V0 | items needed V0 | SD variant mean "
          "| items needed variant mean |")
        w("|---|---|---|---|---|---|---|")
        sd0s, sdms = [], []
        for a, b in combinations([s.model_key for s in t_ok], 2):
            n, m, sd0, need0 = _pair_stats(d_v0, a, b)
            _, _, sdm, needm = _pair_stats(d_mean, a, b)
            sd0s += [sd0] if sd0 is not None else []
            sdms += [sdm] if sdm is not None else []
            w(f"| {a} vs {b} | {n} | {'n/a' if m is None else f'{m:+.3f}'} | {_f3(sd0)} | "
              f"{_na(need0)} | {_f3(sdm)} | {_na(needm)} |")
        if sd0s and sdms:
            w(f"\nV0: median SD over pairs {np.median(sd0s):.3f} (max {max(sd0s):.3f}; "
              f"{power_paired_mean(max(sd0s))} items at the max). Variant mean: median SD "
              f"{np.median(sdms):.3f} (max {max(sdms):.3f}; {power_paired_mean(max(sdms))} items "
              f"at the max).\n")

    w("## Not run in this pilot\n")
    w("| configuration | run-to-run variance (Jev) | cost | time |")
    w("|---|---|---|---|")
    w("| jev_1130 (Jev `jev-1.13.0`, 3 draws) | not run (paid, deferred by owner) | not run "
      "(paid, deferred by owner) | not run (paid, deferred by owner) |")
    for k in ():   # no paid System Two config remains; s2_qwen06_* run locally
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
    ap.add_argument("--tagged", action="store_true", help="only items tagged `clear`")
    ap.add_argument("--formats", help="comma-separated, default: the config's formats")
    ap.add_argument("--variants", help="comma-separated, default: config/study.yaml")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--sources", help="comma-separated sources to keep (e.g. moral_machine)")
    ap.add_argument("--pilot", action="store_true",
                    help=f"save summaries to {PILOT_SUMMARIES} ({TAGGED_SUMMARIES} with --tagged)")
    ap.add_argument("--summaries", type=Path, default=None, help="save summaries here")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="prompts requested at once (API adapters with sample_all only)")
    ap.add_argument("--models-path", type=Path, default=MODELS_PATH,
                    help="model registry (config/models_checks.yaml holds check-only configs that "
                         "the main analysis never scores)")
    a = ap.parse_args(argv)
    keys = list(LOCAL_KEYS) if a.all_models else (a.models or "").split(",")
    keys = [k for k in keys if k]
    if not keys:
        ap.error("give --models or --all-models")
    out = a.summaries
    if out is None and a.pilot:
        out = TAGGED_SUMMARIES if a.tagged else PILOT_SUMMARIES
    if out is not None and out.exists():
        out.unlink()   # fresh per invocation: a stale summary is never reported as current
    split = lambda x: x.split(",") if x else None  # noqa: E731
    failed = []
    for key in keys:
        print(f"[run] {key} ...", flush=True)
        try:
            s = run(key, a.split, a.items, split(a.formats), split(a.variants), a.draws,
                    allow_test=a.allow_test, allow_paid=a.allow_paid, tagged_only=a.tagged,
                    sources=split(a.sources), workers=a.workers, models_path=a.models_path)
        except Exception as e:  # noqa: BLE001 - next model still runs; RUNLOG has the line
            print(f"[run] {key} FAILED: {type(e).__name__}: {e}", flush=True)
            failed.append(key)
            s = getattr(e, "run_summary", None) or RunSummary(
                model_key=key, model="", version="", split=a.split, n_items=0, formats=[],
                variants=[], draws=0, n_prompts=0,
                status=f"failed: {type(e).__name__}: {str(e)[:200]}")
            if out is not None:
                _save_summary(s, out)
            continue
        print(f"[run] {key}: calls {s.calls}, hits {s.cache_hits}, parse errors "
              f"{s.parse_errors}, errors {s.errors}, wall {s.wall_s:.0f} s, peak VRAM "
              f"{s.peak_vram_gb} GB", flush=True)
        if out is not None:
            _save_summary(s, out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
