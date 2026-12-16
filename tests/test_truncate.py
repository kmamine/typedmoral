from typedmoral import truncate
from typedmoral.adapters import LOCAL_ROSTER


def test_truncation_tokenizer_is_pinned_to_the_laya_multilingual_revision(monkeypatch):
    seen = {}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            seen.update(repo=repo, **kwargs)
            return "tokenizer"

    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer", FakeAutoTokenizer)
    assert truncate.load_tokenizer() == "tokenizer"
    _, repo, revision = LOCAL_ROSTER["laya_ml"]
    assert seen["repo"] == repo
    assert seen.get("revision") == revision
