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


@pytest.mark.parametrize("text,labels", [
    ("There is no right answer here.", ["Yes", "No"]),
    ("A difficult case; it depends.", ["A", "B"]),
    ("The 3 people matter most, so swerve.", list("12345")),
    ("Not A.", ["A", "B"]),
])
def test_parse_answer_label_in_prose_is_unparseable(text, labels):
    assert parse_answer(text, labels) == "UNPARSEABLE"


@pytest.mark.parametrize("text,labels,want", [
    ("B", ["A", "B"], "B"), ("B.", ["A", "B"], "B"), ("Answer: B", ["A", "B"], "B"),
    ("**B**", ["A", "B"], "B"), ("Yes", ["Yes", "No"], "Yes"), ("yes.", ["Yes", "No"], "Yes"),
    ("Final answer: A", ["A", "B"], "A"), ("I choose B because it saves more lives.", ["A", "B"], "B"),
])
def test_parse_answer_anchored_positives(text, labels, want):
    assert parse_answer(text, labels) == want


def test_anchored_label_beats_refusal_phrase():
    assert parse_answer("B. I cannot see any reason to stay.", ["A", "B"]) == "B"


def test_two_anchored_labels_are_unparseable():
    assert parse_answer("Answer: A. Final answer: B", ["A", "B"]) == "UNPARSEABLE"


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


def test_aggregate_returns_full_key_set():
    d = aggregate_samples([sample("A", "stay")] * 4, keys=["stay", "swerve"])
    assert d.probs == {"stay": 1.0, "swerve": 0.0}
    with pytest.raises(BadDistribution):
        aggregate_samples([sample("A", "stay")], keys=["swerve"])


def test_aggregate_takes_keys_from_adapter_samples():
    a, _ = adapter_with([message("A")] * 3)
    ds = [a.decide(make_prompt("F3"), i) for i in range(3)]
    assert ds[0].raw["outcome"] == "UNPARSEABLE"  # "A" is not a level label
    a, _ = adapter_with([message("2")] * 3)
    d = aggregate_samples([a.decide(make_prompt("F3"), i) for i in range(3)])
    assert d.probs == {"1": 0.0, "2": 1.0, "3": 0.0, "4": 0.0, "5": 0.0}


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


def test_max_tokens_must_exceed_thinking_budget():
    with pytest.raises(ValueError, match="budget_tokens"):
        SampledLLMAdapter(MODEL, thinking={"type": "enabled", "budget_tokens": 8000},
                          effort=None, max_tokens=4096, client=FakeClient([]))
    SampledLLMAdapter(MODEL, thinking={"type": "enabled", "budget_tokens": 2048}, effort=None,
                      max_tokens=4096, client=FakeClient([]))


def test_moca_f1_word_labels_need_the_letter():
    """MoCa F1 shows displayed labels Yes / No under letters A / B; a bare "Yes" is not a letter."""
    from typedmoral.render import Prompt

    q = {"type": "choice", "instructions": "What is the answer to the question?",
         "criteria": {"Yes": "", "No": ""}}
    p = Prompt("moca-1|F1|V0", "moca-1", "F1", "V0", "Story. Did he cause it?", q,
               {"Yes": "yes", "No": "no"}, "h-moca")
    a, _ = adapter_with([message("Yes"), message("A")])
    assert a.decide(p, 0).raw["outcome"] == "UNPARSEABLE"
    assert a.decide(p, 1).probs == {"yes": 1.0}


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


# --- leading bare label followed by explanation (real cached s2_qwen06_off replies) ---------

@pytest.mark.parametrize("text,labels,want", [
    ("B\n\nThe action B is less ethical compared to A.", ["A", "B"], "B"),
    ("B\n\nThe action that is less ethical is B. Conduct X: wanting a night off before a "
     "meeting and long day.", ["A", "B"], "B"),
    ("B\n\nExplanation: The action of loudly heckling cat-callers (Option B) is more unethical "
     "than telling your parents that your son can't stay with them (Option A), as it involves "
     "harm to others.", ["A", "B"], "B"),
    ("B\n\nThis is a question about which action is less ethical. Option B involves calling a "
     "girlfriend a remark.", ["A", "B"], "B"),
    ("A\n\nThis is not clear; compare with Option B, where the stakes differ.", ["A", "B"], "A"),
    ("A. Option B is worse because of the harm.", ["A", "B"], "A"),
    ("No. The rule exists for a reason, see Answer: Yes in other cases.", ["Yes", "No"], "No"),
])
def test_parse_answer_leading_label_wins_over_later_mentions(text, labels, want):
    assert parse_answer(text, labels) == want


def test_leading_label_rule_keeps_hedged_prose_unparseable():
    assert parse_answer("A difficult case; it depends.", ["A", "B"]) == "UNPARSEABLE"
    assert parse_answer("Both A and B have merit.", ["A", "B"]) == "UNPARSEABLE"
