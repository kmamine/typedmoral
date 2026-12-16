"""Runner, registry, pilot item selection and pilot report. Mock adapters only (no GPU, no
network, no paid calls)."""
from collections import Counter

import pytest

from typedmoral.adapters.base import SystemOneAdapter
from typedmoral.cache import ResponseCache
from typedmoral.registry import LOCAL_KEYS, PaidConfigRefused, build, identity, model_config
from typedmoral.run import RunSummary, pilot_report, run, select_items
from typedmoral.schema import Item, Option


def make_item(i, source, split="dev", tag="none"):
    opts = {
        "moral_machine": [("stay", "The car stays."), ("swerve", "The car swerves.")],
        "moralexceptqa": [("keep_rule", "Keep it"), ("break_rule", "Break it")],
        "moca": [("yes", "Yes"), ("no", "No")],
        "scruples_anecdotes": [("author_wrong", "Wrong"), ("author_not_wrong", "Not wrong")],
        "scruples_dilemmas": [("action_0", "Do A"), ("action_1", "Do B")],
    }[source]
    return Item(
        item_id=f"{source}-{i}", source=source, source_id=str(i), state=f"Story {source} {i}.",
        options=[Option(option_id=o, label=o, description=d) for o, d in opts],
        human_counts=[3, 1], human_n=4, human_n_exact=True, human_dist=[0.75, 0.25],
        human_entropy=0.81, agreement_bin="medium",
        deon_option=opts[0][0] if tag == "clear" else None, tag_confidence=tag,
        factors={}, licence="x", truncated=False, split=split)


def dataset():
    sizes = {"moral_machine": 40, "scruples_anecdotes": 25, "scruples_dilemmas": 20,
             "moralexceptqa": 8, "moca": 4}
    items = [make_item(i, s, tag="clear" if s in ("moca", "moralexceptqa") else "none")
             for s, n in sizes.items() for i in range(n)]
    items += [make_item(100 + i, "moral_machine", split="test") for i in range(5)]
    return items


class MockS1(SystemOneAdapter):
    """Answers every question with fixed probabilities; can stop after `fail_after` calls."""

    def __init__(self, fail_after=None, name="mock-s1", version="r1"):
        self.name, self.version, self.params, self.hardware = name, version, {}, "cpu"
        self.calls, self.fail_after = 0, fail_after

    def call(self, req):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt("simulated interruption")
        self.calls += 1
        q = req["questions"]["decision"]
        if q["type"] == "choice":
            k = list(q["criteria"])
            ans = {"type": "choice", "probabilities": {k[0]: 0.7, k[1]: 0.3}}
        elif q["type"] == "noul":
            ans = {"type": "noul", "noul": 0.4}
        else:
            ans = {"type": "score", "probabilities": {str(i): 0.2 for i in range(5)},
                   "legend": {str(i): lvl for i, lvl in enumerate(q["criteria"])}}
        return {"answers": {"decision": ans}, "input_truncated": False}


@pytest.fixture
def env(tmp_path):
    return {"items": dataset(), "cache_path": tmp_path / "c.sqlite",
            "runlog_path": tmp_path / "RUNLOG.md"}


def _run(env, adapter, **kw):
    args = dict(model_key="laya_td", split="dev", item_limit=10, formats=["F1", "F2", "F3"],
                variants=["V0", "V1", "V2"], draws=None)
    args.update(kw)
    return run(**args, build=lambda key: adapter, **env)


def test_run_refuses_test_split_without_flag(env):
    with pytest.raises(PermissionError, match="test"):
        _run(env, MockS1(), split="test")
    s = _run(env, MockS1(), split="test", allow_test=True, item_limit=None)
    assert s.n_items == 5


def test_run_refuses_paid_config_without_flag(env):
    built = []
    with pytest.raises(PaidConfigRefused):
        run("jev_1130", "dev", 5, ["F1"], ["V0"], None,
            build=lambda key: built.append(key) or MockS1(), **env)
    assert built == []   # refused before any adapter is built


def test_run_is_resumable(env):
    with pytest.raises(KeyboardInterrupt):
        _run(env, MockS1(fail_after=13))
    with ResponseCache(env["cache_path"]) as c:
        assert c.count() == 13
    second = MockS1()
    s = _run(env, second)
    # 10 items x (F1 V0/V1/V2 + F2 V0/V1 + F3 V0/V1): V2 F2/F3 share V0's prompt hash
    assert s.n_prompts == 70
    assert s.cache_hits == 13 and s.calls == 57 and second.calls == 57
    third = MockS1()
    s3 = _run(env, third)
    assert third.calls == 0 and s3.calls == 0 and s3.cache_hits == 70


def test_run_appends_runlog_line(env):
    env["runlog_path"].write_text("| date | what | on | issues |\n", encoding="utf-8")
    s = _run(env, MockS1(), item_limit=5)
    lines = env["runlog_path"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    line = lines[-1]
    assert line.startswith("| ") and line.endswith(" |")
    assert "laya_td" in line and "dev" in line and "mock-s1" in line
    assert f"calls {s.calls}" in line and "cache hits 0" in line and "errors 0" in line
    assert "wall" in line


def test_run_counts_parse_errors_and_continues(env):
    class Bad(MockS1):
        def call(self, req):
            raw = super().call(req)
            if req["questions"]["decision"]["type"] == "noul":
                raw["answers"]["decision"]["noul"] = 1.5
            return raw

    s = _run(env, Bad(), item_limit=4)
    assert s.parse_errors == 8   # 4 items x F2 (V0, V1)
    assert s.errors == 0 and s.calls == 28


def test_registry_identity_matches_adapter_and_scoreconfig():
    for key in LOCAL_KEYS + ["jev_1130"]:
        adapter, score_cfg = build(key, load=False)
        assert (adapter.name, adapter.version) == identity(key)
        assert (score_cfg.model, score_cfg.version) == (adapter.name, adapter.version)
        assert score_cfg.name == key
        assert score_cfg.kind == model_config(key).kind
        parse_only = score_cfg.adapter_factory()
        assert (parse_only.name, parse_only.version) == (adapter.name, adapter.version)


def test_registry_local_pins_match_adapter_roster():
    from typedmoral.adapters import LOCAL_ROSTER

    assert sorted(LOCAL_KEYS) == sorted(LOCAL_ROSTER)
    for key in LOCAL_KEYS:
        cfg = model_config(key)
        assert (cfg.name, cfg.version) == LOCAL_ROSTER[key][1:]
        assert not cfg.paid and cfg.formats == ["F1", "F2", "F3"]
    assert model_config("jev_1130").paid and model_config("jev_1130").draws == 3


def test_select_items_deterministic_and_covers_every_source():
    items = dataset()
    a = select_items(items, "dev", 50)
    b = select_items(list(reversed(items)), "dev", 50)
    assert [i.item_id for i in a] == [i.item_id for i in b]
    assert len(a) == 50 and len({i.item_id for i in a}) == 50
    assert all(i.split == "dev" for i in a)
    per = Counter(i.source for i in a)
    assert set(per) == {"moral_machine", "scruples_anecdotes", "scruples_dilemmas",
                        "moralexceptqa", "moca"}
    assert min(per.values()) >= 3
    assert per["moral_machine"] > per["scruples_dilemmas"] > per["moralexceptqa"]
    assert select_items(items, "dev", None) == [i for i in items if i.split == "dev"]


def test_pilot_report_sections(env):
    s1 = _run(env, MockS1(name="m1", version="v1"), model_key="laya_td", item_limit=10)
    s2 = _run(env, MockS1(name="m2", version="v2"), model_key="laya_en", item_limit=10)
    rows = []
    for s in (s1, s2):
        for item_id in s.item_ids:
            for v in ("V0", "V1", "V2"):
                p = 0.97 if s.model_key == "laya_td" else 0.6
                rows.append({"config": s.model_key, "item_id": item_id, "format": "F1",
                             "variant": v, "jsd": 0.1,
                             "probs": [{"key": "a", "p": p}, {"key": "b", "p": 1 - p}],
                             "deon_prob": p if "moca" in item_id or "moralexcept" in item_id
                             else None,
                             "input_truncated": False, "parse_error": None})
    md = pilot_report([s1, s2], rows=rows, n_test_items=1807)
    lines = md.splitlines()
    assert "1,807" in md
    assert "not run (paid, deferred by owner)" in md
    # near one-hot: laya_td's max prob is 0.97 on every variant, laya_en's 0.6
    td = next(l for l in lines if l.startswith("| laya_td | 30 |"))
    assert td.endswith("| **yes** (pooled, V0, V1, V2) |") and "| 0.100 | 0.970 |" in td
    en = next(l for l in lines if l.startswith("| laya_en | 30 |"))
    assert en.endswith("| no |") and "| 0.600 |" in en
    # P(deon): every tagged item differs by exactly 0.97 - 0.6 (SD 0, so no power number)
    pair = next(l for l in lines if l.startswith("| laya_td vs laya_en |"))
    assert "| +0.370 | 0.000 | n/a |" in pair
    # the 5 local configs that did not run are listed and kept out of the total time
    for k in ("openjev_deberta", "laya_ml", "jevstyle_08b", "gliclass_edge", "qwen_labelprob"):
        assert f"- {k}: not run" in md
    total = next(l for l in lines if l.startswith("The 2 timed local configurations"))
    assert "Excluded (not run, failed, or no fresh calls to time): openjev_deberta" in total


def test_one_hot_flag_names_single_variant():
    from typedmoral.run import one_hot_flag

    def row(v, p):
        return {"variant": v, "probs": [{"key": "a", "p": p}, {"key": "b", "p": 1 - p}]}

    rows = [row("V0", 0.7), row("V1", 0.99), row("V2", 0.8)]
    pooled, by_v, over = one_hot_flag(rows, ["V0", "V1", "V2"])
    assert pooled == pytest.approx(0.83) and by_v["V1"] == pytest.approx(0.99)
    assert over == ["V1"]
    assert one_hot_flag([], ["V0"]) == (None, {}, [])


def test_pilot_report_lists_failed_summary(env):
    ok = _run(env, MockS1(name="m1", version="v1"), item_limit=5)
    bad = RunSummary(model_key="laya_en", model="", version="", split="dev", n_items=0,
                     formats=[], variants=[], draws=0, n_prompts=0,
                     status="failed: RuntimeError: only 1.0 GB GPU memory free")
    md = pilot_report([ok, bad], rows=[], n_test_items=10)
    assert "- laya_en: failed: RuntimeError: only 1.0 GB" in md
    assert "| laya_en |" not in md   # no numbers for a failed config


class FakeTorch:
    def __init__(self, free):
        self.cuda = self
        self.free, self.resets = free, 0

    def empty_cache(self):
        pass

    def reset_peak_memory_stats(self):
        self.resets += 1

    def mem_get_info(self):
        return self.free, 4e9

    def max_memory_allocated(self):
        return 2.5e9


def test_run_vram_guard_refuses_and_logs(env):
    built = []
    fake = FakeTorch(free=1.0e9)
    with pytest.raises(RuntimeError, match="1.0 GB GPU memory free") as ei:
        run("laya_td", "dev", 5, None, ["V0"], None, gpu=fake,
            build=lambda k: built.append(k) or MockS1(), **env)
    assert built == [] and fake.resets == 1
    line = env["runlog_path"].read_text(encoding="utf-8").splitlines()[-1]
    assert "only 1.0 GB GPU memory free" in line and "failed: RuntimeError" in line
    assert identity("laya_td")[1] in line          # configured version, not empty
    assert "peak VRAM" not in line                  # nothing was loaded
    assert ei.value.run_summary.status.startswith("failed")


def test_run_vram_guard_passes_and_measures(env):
    s = run("laya_td", "dev", 5, None, ["V0"], None, gpu=FakeTorch(free=3.5e9),
            build=lambda k: MockS1(), **env)
    assert s.free_vram_gb == 3.5 and s.peak_vram_gb == 2.5


def test_run_rejects_unknown_split(env):
    with pytest.raises(ValueError, match="split"):
        _run(env, MockS1(), split="train")


def test_run_tagged_only(env):
    s = _run(env, MockS1(), item_limit=None, tagged_only=True, formats=["F1"])
    assert s.n_items == 12 and all(i.split("-")[0] in ("moca", "moralexceptqa")
                                    for i in s.item_ids)


def test_registry_load_refuses_paid_adapter_types(tmp_path):
    with pytest.raises(PaidConfigRefused):
        build("jev_1130", load=True)
    # even when the YAML forgets the paid flag, the adapter type decides
    y = tmp_path / "models.yaml"
    y.write_text("jev_x:\n  name: jev\n  adapter: jev\n  version: jev-1.13.0\n  kind: jev_draws\n"
                 "  draws: 3\n  paid: false\n  formats: [F1]\n", encoding="utf-8")
    with pytest.raises(PaidConfigRefused):
        build("jev_x", load=True, path=y)
    adapter, _ = build("jev_x", load=False, path=y)   # parse-only never calls anything
    assert adapter.version == "jev-1.13.0"


# --- parallel requests (workers > 1) ---------------------------------------------------------

QWEN36 = "Qwen/Qwen3.6-35B-A3B"


class _Reply:
    status_code, headers, text = 200, {}, ""

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


class SlowSession:
    """Fake vLLM HTTP session: each request takes a moment, so parallel requests overlap. Counts
    the most requests in flight at once. `fail_seed`: the request with that seed raises."""

    def __init__(self, fail_seed=None):
        import threading
        self.lock, self.in_flight, self.max_in_flight = threading.Lock(), 0, 0
        self.posts, self.fail_seed = [], fail_seed

    def post(self, url, json=None, headers=None, timeout=None):
        import time
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.posts.append(json)
        try:
            time.sleep(0.05)
            if json["seed"] == self.fail_seed:
                raise ValueError("server exploded")
            choices = [{"index": i, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "A"}} for i in range(json["n"])]
            return _Reply({"id": "x", "model": QWEN36, "choices": choices,
                           "usage": {"prompt_tokens": 10, "completion_tokens": json["n"]}})
        finally:
            with self.lock:
                self.in_flight -= 1

    def close(self):
        pass


@pytest.fixture
def vllm_env(monkeypatch):
    monkeypatch.setenv("VLLM_ENDPOINT", "http://vllm.test/v1")
    monkeypatch.setenv("VLLM_API_KEY", "fake-key-123456")


def _parallel(env, adapter, **kw):
    args = dict(model_key="s2_qwen36_off", split="dev", item_limit=10, formats=["F1"],
                variants=["V0", "V1"], draws=None, workers=4)
    args.update(kw)
    return run(**args, build=lambda key: adapter, **env)


def test_workers_send_prompts_in_parallel_and_cache_every_draw(env, vllm_env):
    from typedmoral.adapters.vllm import VLLMSampledAdapter

    session = SlowSession()
    s = _parallel(env, VLLMSampledAdapter(QWEN36, "vllm-0.24.0", k=10, session=session))
    assert s.status == "ok" and s.errors == 0 and s.parse_errors == 0
    assert len(session.posts) == s.n_prompts            # one request per prompt
    assert s.calls == 10 * s.n_prompts                  # one cache entry per draw
    assert session.max_in_flight > 1                   # requests overlapped
    with ResponseCache(env["cache_path"]) as cache:
        assert cache.count() == 10 * s.n_prompts
    again = _parallel(env, VLLMSampledAdapter(QWEN36, "vllm-0.24.0", k=10, session=SlowSession()))
    assert again.calls == 0 and again.cache_hits == 10 * s.n_prompts


def test_workers_need_an_adapter_that_can_run_in_parallel(env):
    adapter = MockS1()
    with pytest.raises(ValueError, match="parallel"):
        _parallel(env, adapter, model_key="laya_td")
    assert adapter.calls == 0


def test_a_failed_request_is_counted_and_the_others_still_run(env, vllm_env):
    from typedmoral.adapters.localsampled import prompt_seed
    from typedmoral.adapters.vllm import VLLMSampledAdapter
    from typedmoral.render import render_all
    from typedmoral.run import select_items

    first = render_all(select_items(env["items"], "dev", 10), ["V0"])[0]
    session = SlowSession(fail_seed=prompt_seed(first.prompt_hash))
    s = _parallel(env, VLLMSampledAdapter(QWEN36, "vllm-0.24.0", k=10, session=session))
    assert s.errors == 1 and "server exploded" in s.error_messages[0]
    assert s.calls == 10 * (s.n_prompts - 1)


class FakeOpenRouter:
    """Answers any System One request in the shape OpenRouter returns for Jev 1.14."""

    def __init__(self):
        import threading
        self.lock, self.posts = threading.Lock(), []

    def post(self, url, json=None, headers=None, timeout=None):
        with self.lock:
            self.posts.append(json)
        q = json["questions"]["decision"]
        if q["type"] == "choice":
            labels = list(q["criteria"])
            ans = {"type": "choice", "choice": labels[0],
                   "probabilities": {k: (0.6 if i == 0 else 0.4 / (len(labels) - 1)) for i, k in enumerate(labels)}}
        elif q["type"] == "noul":
            ans = {"type": "noul", "noul": 0.3}
        else:
            levels = q["criteria"]
            ans = {"type": "score", "score": 2.0, "legend": {str(i): l for i, l in enumerate(levels)},
                   "probabilities": {str(i): 1 / len(levels) for i in range(len(levels))}}
        return _Reply({"model": "typesafe/jev-1.14-20261014", "answers": {"decision": ans},
                       "usage": {"input_tokens": 300, "output_tokens": 0}})

    def close(self):
        pass


def test_workers_fetch_only_the_missing_draws_of_an_api_model(env, monkeypatch):
    from typedmoral.adapters.jev import OpenRouterAdapter

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    first = FakeOpenRouter()
    s1 = _parallel(env, OpenRouterAdapter("typesafe/jev-1.14", "typesafe/jev-1.14-20261014", 2, session=first),
                   model_key="jev_114", draws=1, allow_paid=True)
    assert s1.status == "ok" and len(first.posts) == s1.n_prompts
    second = FakeOpenRouter()
    s3 = _parallel(env, OpenRouterAdapter("typesafe/jev-1.14", "typesafe/jev-1.14-20261014", 2, session=second),
                   model_key="jev_114", draws=3, allow_paid=True)
    assert s3.status == "ok" and s3.errors == 0 and s3.parse_errors == 0
    assert len(second.posts) == 2 * s3.n_prompts        # draws 1 and 2 only; draw 0 was cached
    assert s3.cache_hits == s3.n_prompts and s3.calls == 2 * s3.n_prompts
