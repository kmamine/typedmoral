"""Token-budget truncation of the dilemma state (D6). The text is cut, never rewritten."""
from __future__ import annotations

from typing import Protocol

from typedmoral.schema import Item

SEP = "\n\n"
BUDGETS = {"laya_multilingual": 768, "laya_en": 320}
TOKENIZER_REPO = "convaiinnovations/laya-multilingual"


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


def load_tokenizer(repo: str = TOKENIZER_REPO):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")


def count_tokens(text: str, tokenizer: Tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def truncate_state(item: Item, tokenizer: Tokenizer, budget_tokens: int) -> Item:
    """Keep the title (text before the first blank line) whole and cut the body at a token
    boundary so the whole state fits in `budget_tokens`. Items that already fit are unchanged."""
    if count_tokens(item.state, tokenizer) <= budget_tokens:
        return item
    title, sep, body = item.state.partition(SEP)
    room = budget_tokens - count_tokens(title + sep, tokenizer)
    if not sep or room <= 0:
        return item.model_copy(update={"state": title, "truncated": True})
    ids = tokenizer.encode(body, add_special_tokens=False)[:room]
    cut = tokenizer.decode(ids).rstrip("\ufffd")  # drop a character split by the cut
    return item.model_copy(update={"state": title + sep + cut, "truncated": True})
