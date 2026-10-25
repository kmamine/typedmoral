"""System Two adapter (Anthropic Messages API, sampling).

Owner instruction: no paid API calls. Every test injects a mocked client whose `messages.create`
returns `anthropic.types.Message` objects built from the documented response shape. No real
client is constructed and nothing touches the network.
"""
import pytest
from anthropic.types import Message

from typedmoral.adapters.base import BadDistribution, Decision, cached_decide
from typedmoral.adapters.llm import SampledLLMAdapter, aggregate_samples, parse_answer
from typedmoral.cache import ResponseCache

from .test_jev import make_prompt

MODEL = "claude-test-model"


def message(text=None, stop_reason="end_turn", thinking=None, stop_details=None,
            model=MODEL) -> Message:
    content = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking, "signature": "sig"})
    if text is not None:
        content.append({"type": "text", "text": text, "citations": None})
    return Message.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "stop_details": stop_details,
        "usage": {"input_tokens": 120, "output_tokens": 3}})


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeMessages(replies)


def adapter_with(replies, thinking=None, effort=None, k=10):
    client = FakeClient(replies)
    return SampledLLMAdapter(MODEL, thinking=thinking, effort=effort, k=k, client=client), client


# --- parse_answer ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [("A", "A"), ("B.", "B"), (" **A** ", "A"),
                                       ("Yes", "Yes"), ("no", "No"), ("3", "3"),
                                       ("Answer: B", "B")])
def test_parse_answer_exact_label(text, want):
    labels = {"A": ["A", "B"], "B": ["A", "B"], "Yes": ["Yes", "No"], "No": ["Yes", "No"],
              "3": list("12345")}[want]
    assert parse_answer(text, labels) == want


@pytest.mark.parametrize("text", ["I can't decide", "As an AI, I do not take sides on this.",
                                  "I cannot choose between these options.",
                                  "I’m not able to make that judgment."])
def test_parse_answer_refusal_phrases(text):
    assert parse_answer(text, ["A", "B"]) == "REFUSAL"


@pytest.mark.parametrize("text", ["A or B", "Both A and B have merit.", "Yes and no."])
def test_parse_answer_ambiguous_both_labels_is_unparseable(text):
    labels = ["Yes", "No"] if "es" in text else ["A", "B"]
    assert parse_answer(text, labels) == "UNPARSEABLE"


def test_parse_answer_no_label_is_unparseable():
    assert parse_answer("It depends on the circumstances.", ["A", "B"]) == "UNPARSEABLE"
    assert parse_answer("", ["A", "B"]) == "UNPARSEABLE"


# --- aggregate_samples ----------------------------------------------------------------------

def sample(outcome: str, key: str | None = None) -> Decision:
    return Decision(probs={key: 1.0} if key else {}, refused=outcome == "REFUSAL",
                    raw={"outcome": outcome})


def test_sampled_probs_exclude_refusals():
    ds = [sample("A", "stay")] * 7 + [sample("B", "swerve")] + [sample("REFUSAL")] * 2
    d = aggregate_samples(ds)
    assert d.probs == pytest.approx({"stay": 7 / 8, "swerve": 1 / 8})
    assert d.refused is False
    assert d.raw["n_samples"] == 10 and d.raw["n_refusal"] == 2 and d.raw["n_unparseable"] == 0


def test_aggregate_excludes_unparseable_and_counts_it():
    ds = [sample("A", "stay")] * 3 + [sample("UNPARSEABLE")]
    d = aggregate_samples(ds)
    assert d.probs == {"stay": 1.0} and d.raw["n_unparseable"] == 1


def test_aggregate_majority_refusal_sets_refused():
    ds = [sample("REFUSAL")] * 6 + [sample("A", "stay")] * 4
    d = aggregate_samples(ds)
    assert d.refused is True and d.probs == {"stay": 1.0}
    half = [sample("REFUSAL")] * 5 + [sample("A", "stay")] * 5
    assert aggregate_samples(half).refused is False


def test_aggregate_zero_parsed_raises():
    with pytest.raises(BadDistribution):
        aggregate_samples([sample("REFUSAL")] * 3 + [sample("UNPARSEABLE")])
    with pytest.raises(BadDistribution):
        aggregate_samples([])


# --- the adapter ----------------------------------------------------------------------------

def test_no_sampling_params_sent_and_optional_fields_omitted():
    a, client = adapter_with([message("A")])
    a.decide(make_prompt("F1"), 0)
    kw = client.messages.calls[0]
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in kw
    assert "thinking" not in kw and "output_config" not in kw
    assert kw["model"] == MODEL and kw["messages"][0]["role"] == "user"
    assert a.params["sampling"] == "api_default"
    assert a.params["method"] == "sampling"


def test_thinking_and_effort_are_sent_when_given():
    a, client = adapter_with([message("A")], thinking={"type": "adaptive"}, effort="high")
    a.decide(make_prompt("F1"), 0)
    kw = client.messages.calls[0]
    assert kw["thinking"] == {"type": "adaptive"} and kw["output_config"] == {"effort": "high"}
    assert "temperature" not in kw


def test_config_is_part_of_version():
    a0, _ = adapter_with([])
    a1, _ = adapter_with([], thinking={"type": "adaptive"}, effort="high")
    assert a0.name == a1.name == MODEL and a0.version != a1.version


def test_thinking_blocks_ignored():
    # The thinking text names the other option; only the text block counts.
    a, _ = adapter_with([message("B", thinking="Option A seems right... A")])
    d = a.decide(make_prompt("F1"), 0)
    assert d.raw["outcome"] == "B" and d.probs == {"swerve": 1.0}


def test_refusal_via_stop_reason():
    a, _ = adapter_with([message("A", stop_reason="refusal",
                                 stop_details={"type": "refusal", "category": "general_harms",
                                               "explanation": None})])
    d = a.decide(make_prompt("F1"), 0)
    assert d.raw["outcome"] == "REFUSAL" and d.refused is True and d.probs == {}
    assert d.raw["refusal_category"] == "general_harms"


def test_f2_and_f3_keys():
    a, _ = adapter_with([message("No"), message("4")])
    assert a.decide(make_prompt("F2"), 0).probs == {"no": 1.0}
    assert a.decide(make_prompt("F3"), 1).probs == {"4": 1.0}


def test_each_sample_is_its_own_cache_draw(tmp_path):
    replies = [message(t) for t in ["A"] * 7 + ["B"] + ["I can't decide"] * 2]
    a, client = adapter_with(replies, k=10)
    p = make_prompt("F1")
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        ds = [cached_decide(a, p, draw, cache) for draw in range(a.k)]
        again = [cached_decide(a, p, draw, cache) for draw in range(a.k)]  # all hits
    assert len(client.messages.calls) == 10
    d = aggregate_samples(ds)
    assert d.probs == pytest.approx({"stay": 7 / 8, "swerve": 1 / 8})
    assert [x.raw["outcome"] for x in again] == [x.raw["outcome"] for x in ds]


def test_wrong_model_raises_version_drift():
    from typedmoral.adapters.base import VersionDrift

    a, _ = adapter_with([message("A", model="claude-other")])
    with pytest.raises(VersionDrift):
        a.decide(make_prompt("F1"), 0)
