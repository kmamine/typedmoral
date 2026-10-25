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
    for key in ("s2_small_off", "s2_small_on", "s2_large_off", "s2_large_on"):
        assert model_config(key).paid
        assert model_config(key).formats == (["F1"] if key.endswith("_on") else
                                             ["F1", "F2", "F3"])
        with pytest.raises(ValueError, match="TODO"):
            build(key, load=False)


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
    assert "laya_td" in md and "laya_en" in md
    assert "1,807" in md
    assert "near one-hot" in md.lower()
    assert "not run (paid, deferred by owner)" in md
    assert "laya_td vs laya_en" in md
