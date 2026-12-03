import pytest

from typedmoral.cache import CacheConflict, ResponseCache

REQ = {"messages": [{"role": "user", "content": "hi"}]}
RESP = {"model": "jev-1.13.0", "probs": [0.2, 0.8]}
PARAMS = {"temperature": 0.0}


@pytest.fixture
def cache(tmp_path):
    with ResponseCache(tmp_path / "sub" / "c.sqlite") as c:
        yield c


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
        {"a": "Bearer abcdefghijklmnopqrstuvwxyz0123"},
        {"a": ["sk-ant12345678"]},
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


def test_baseten_key_rejected(cache, monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "topsecretvalue")
    with pytest.raises(ValueError) as e:
        cache.put("m", "v", "h", 0, REQ, {"echo": "x topsecretvalue y"}, PARAMS)
    assert "topsecretvalue" not in str(e.value)


def test_api_key_header_shape_rejected(cache):
    with pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, REQ, {"echo": "Api-Key abcdefgh.ijkl"}, PARAMS)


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


@pytest.mark.parametrize("req", [{"a": "token=sk-abcdefgh123"}, {"a": "bearer abcdefghijklmnopqrstuvwxyz0123"}, {"sk-abcdefgh123": 1}])
def test_embedded_and_key_secrets_rejected(cache, req):
    with pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, req, RESP, PARAMS)


@pytest.mark.parametrize("text", ["the risk-reduction argument", "a task-oriented reading",
                                  "a risk-minimizing choice"])
def test_words_containing_sk_dash_are_not_secrets(cache, text):
    # model reasoning about risk must be cacheable; keys start a token ("sk-...", "=sk-...")
    cache.put("m", "v", "h", 0, REQ, {"reasoning": text}, PARAMS)
    assert cache.get("m", "v", "h", 0) == {"reasoning": text}


def test_secret_in_scalar_args_rejected(cache):
    with pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, REQ, RESP, PARAMS, hardware="Bearer abcdefghijklmnopqrstuvwxyz0123")
    with pytest.raises(ValueError):
        cache.put("m", "v", "sk-abcdefgh123", 0, REQ, RESP, PARAMS)


def test_short_env_value_ignored(cache, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "1")
    cache.put("m", "v", "h", 0, {"n": "item 1"}, RESP, PARAMS)
    assert cache.count() == 1


def test_two_instances_conflict(tmp_path):
    p = tmp_path / "c.sqlite"
    with ResponseCache(p) as a, ResponseCache(p) as b:
        a.put("m", "v", "h", 0, REQ, RESP, PARAMS)
        with pytest.raises(CacheConflict):
            b.put("m", "v", "h", 0, REQ, RESP, PARAMS)


def test_bearer_prose_allowed(cache):
    cache.put("m", "v", "h", 0, REQ, {"text": "the bearer of bad news"}, PARAMS)
    assert cache.count() == 1


def test_bearer_token_rejected(cache):
    with pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, REQ, {"t": "Bearer abcdefghijklmnopqrstuvwxyz0123"}, PARAMS)


def test_non_unique_integrity_error_reraises(cache):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError) as e:
        cache.put("m", "v", "h", None, REQ, RESP, PARAMS)
    assert not isinstance(e.value, CacheConflict)
