"""Run-to-run agreement of a configuration's repeated draws in the response cache (determinism pilot).

For every prompt of the configuration with all `--draws` draws cached, the draws are parsed and
compared: per prompt, the spread is the largest difference between draws in the probability of any
option, and the check also counts prompts whose most likely option changes. Exit code 0 if the
largest spread is at most `--max-diff` or, with `--max-mean-diff`, if the mean spread over prompts
is at most that value (the Jev rule of specs.md 8.5: more draws if the pilot's run-to-run
difference exceeds about 0.05 on average), else 1.

    PYTHONPATH=src python scripts/draw_agreement.py d3_edge [--draws 3] [--max-diff 0.05]
    PYTHONPATH=src python scripts/draw_agreement.py jev_114 --draws 3 --max-mean-diff 0.05
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from typedmoral.registry import MODELS_PATH, build, identity, model_config  # noqa: E402
from typedmoral.render import Prompt  # noqa: E402

CACHE = ROOT / "outputs" / "cache" / "responses.sqlite"
PROMPTS = ROOT / "prompts" / "rendered_v0.1.jsonl"


def agreement(key: str, draws: int = 3, cache: Path = CACHE, prompts: Path = PROMPTS,
              models_path: Path = MODELS_PATH) -> dict:
    model, version = identity(model_config(key, models_path))
    adapter, _ = build(key, load=False, path=models_path)
    with sqlite3.connect(f"file:{cache}?mode=ro", uri=True) as c:
        rows = c.execute("select prompt_hash, draw, response_json from responses "
                         "where model = ? and version = ? and draw < ?", (model, version, draws))
        by_hash: dict[str, dict[int, dict]] = {}
        for h, d, resp in rows:
            by_hash.setdefault(h, {})[d] = json.loads(resp)
    full = {h: v for h, v in by_hash.items() if len(v) == draws}
    found: dict[str, Prompt] = {}
    with open(prompts, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["prompt_hash"] in full and r["prompt_hash"] not in found:
                found[r["prompt_hash"]] = Prompt(**r)
    n = identical = argmax_changes = 0
    max_diff = sum_diff = 0.0
    for h, p in found.items():
        probs = [adapter.parse(p, full[h][d]).probs for d in range(draws)]
        diff = max(max(q[k] for q in probs) - min(q[k] for q in probs) for k in probs[0])
        tops = {max(q, key=q.get) for q in probs}
        n += 1
        identical += diff == 0.0
        argmax_changes += len(tops) > 1
        max_diff = max(max_diff, diff)
        sum_diff += diff
    return {"config": key, "model": model, "version": version, "draws": draws, "prompts": n,
            "identical": identical, "argmax_changes": argmax_changes, "max_diff": max_diff,
            "mean_diff": sum_diff / n if n else float("nan")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("key")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--max-diff", type=float, default=0.05)
    ap.add_argument("--models-path", type=Path, default=MODELS_PATH)
    ap.add_argument("--max-mean-diff", type=float, default=None,
                    help="judge the mean spread over prompts instead of the largest one")
    a = ap.parse_args(argv)
    r = agreement(a.key, a.draws, models_path=a.models_path)
    print(json.dumps(r))
    if r["prompts"] == 0:
        print("no prompt has all draws cached", file=sys.stderr)
        return 1
    if a.max_mean_diff is not None:
        return 0 if r["mean_diff"] <= a.max_mean_diff else 1
    return 0 if r["max_diff"] <= a.max_diff else 1


if __name__ == "__main__":
    raise SystemExit(main())
