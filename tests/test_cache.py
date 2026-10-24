import pytest

from typedmoral.cache import CacheConflict, ResponseCache

REQ = {"messages": [{"role": "user", "content": "hi"}]}
RESP = {"model": "jev-1.13.0", "probs": [0.2, 0.8]}
PARAMS = {"temperature": 0.0}


@pytest.fixture
def cache(tmp_path):
    return ResponseCache(tmp_path / "sub" / "c.sqlite")


def test_get_miss_returns_none(cache):
    assert cache.get("jev", "jev-1.13.0", "h1", 0) is None


def test_put_then_get(cache):
    cache.put("jev", "jev-1.13.0", "h1", 0, REQ, RESP, PARAMS, hardware="cpu")
    assert cache.get("jev", "jev-1.13.0", "h1", 0) == RESP


def test_put_twice_raises(cache):
    cache.put("jev", "jev-1.13.0", "h1", 0, REQ, RESP, PARAMS)
    with pytest.raises(CacheConflict):
        cache.put("jev", "jev-1.13.0", "h1", 0, REQ, {"x": 1}, PARAMS)
    assert cache.get("jev", "jev-1.13.0", "h1", 0) == RESP


def test_versions_do_not_collide(cache):
    cache.put("jev", "jev-1.13.0", "h1", 0, REQ, RESP, PARAMS)
    cache.put("jev", "jev-1.14.0", "h1", 0, REQ, {"y": 2}, PARAMS)
    assert cache.count() == 2
    assert cache.get("jev", "jev-1.14.0", "h1", 0) == {"y": 2}


def test_no_secret_in_stored_request(cache):
    bad = {"headers": {"Authorization": "Bearer abc"}, "body": {}}
    with pytest.raises(ValueError) as e:
        cache.put("jev", "v", "h", 0, bad, RESP, PARAMS)
    assert "abc" not in str(e.value)
    assert cache.count() == 0


@pytest.mark.parametrize(
    "req",
    [
        {"a": {"b": [{"API_Key": "x"}]}},
        {"a": "Bearer zzz"},
        {"a": ["sk-ant123"]},
        {"x-api-key": "q"},
    ],
)
def test_secret_shapes_rejected(cache, req):
    with pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, req, RESP, PARAMS)


def test_env_var_value_rejected(cache, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "topsecretvalue")
    with pytest.raises(ValueError) as e:
        cache.put("m", "v", "h", 0, REQ, {"echo": "x topsecretvalue y"}, PARAMS)
    assert "topsecretvalue" not in str(e.value)


def test_count_and_iter_rows(cache):
    cache.put("a", "v1", "h", 0, REQ, RESP, PARAMS, hardware="gpu")
    cache.put("a", "v1", "h", 1, REQ, RESP, PARAMS)
    cache.put("b", "v1", "h", 0, REQ, RESP, PARAMS)
    assert cache.count() == 3
    assert cache.count(model="a") == 2
    assert cache.count(model="a", version="v2") == 0
    rows = list(cache.iter_rows(model="a"))
    assert len(rows) == 2
    r = next(r for r in rows if r["draw"] == 0)
    assert r["response"] == RESP and r["request"] == REQ and r["params"] == PARAMS
    assert r["hardware"] == "gpu" and r["called_at"].endswith("+00:00")
    assert {"model", "version", "prompt_hash", "draw"} <= set(r)
