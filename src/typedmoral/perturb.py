"""Deterministic surface perturbation of item text for the memorisation check (variant S1).

Rule-based only, no language model: person names are swapped within a fixed same-gender list,
contractions are expanded or contracted, US and UK spellings are swapped, small numbers switch
between digits and words, and a few Reddit abbreviations and kin terms are written out. Each
rule keeps the meaning of the text. A model that answers from content should barely move; a
model that recalls a memorised string and its label should move more.

Moral Machine is excluded: its text is rendered from our own template, so it cannot be memorised.
"""
from __future__ import annotations

import random
import re

from typedmoral.config import SEED

# Names that are also common words (Mark, Bill, Rose, Grace, Frank, Ray) are left out.
_MALE = ("Hank Karl John Joe Mike Tom Bob Jim Dave David Paul Peter Steve James Robert "
         "Michael William Richard Thomas Chris Daniel Matt Matthew Andrew Josh Ryan Kevin Brian "
         "Jason Eric Adam Ben Sam Jack Luke Nick Alex Tim Greg George Henry Carl Fred "
         "Tony Scott Jeff Gary Larry Phil Roger Ted Walter Victor Oscar Harry Ian").split()
_FEMALE = ("Mary Sarah Anna Lisa Emma Emily Jessica Jennifer Linda Susan Karen Nancy Laura Amy "
           "Rachel Kate Katie Megan Hannah Lauren Ashley Julia Sophie Olivia Chloe Claire "
           "Helen Alice Lucy Jane Ellen Diana Nina Tina Beth Amanda Nicole Rebecca Melissa "
           "Michelle Kelly Molly Sara Maria Sandra Carol Ruth Joan Paula Wendy Fiona").split()


def _derange(names: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    while True:
        out = names[:]
        rng.shuffle(out)
        if all(a != b for a, b in zip(names, out)):
            return dict(zip(names, out))


_NAMES = {**_derange(_MALE, SEED), **_derange(_FEMALE, SEED + 1)}

_CONTRACT = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot",
    "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "couldn't": "could not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "i'm": "I am", "i've": "I have", "i'll": "I will", "you're": "you are",
    "we're": "we are", "they're": "they are", "it's": "it is", "that's": "that is",
    "he's": "he is", "she's": "she is", "let's": "let us",
}
_CONTRACT.update({"do not": "don't", "does not": "doesn't", "did not": "didn't",
                  "cannot": "can't", "will not": "won't", "is not": "isn't"})
_SPELL = dict(p.split(":") for p in (
    "neighbor:neighbour neighbors:neighbours color:colour favorite:favourite realize:realise "
    "realized:realised apologize:apologise apologized:apologised organize:organise center:centre "
    "behavior:behaviour honor:honour theater:theatre gray:grey traveled:travelled "
    "jewelry:jewellery mom:mum").split())
_SPELL.update({v: k for k, v in list(_SPELL.items())})
_SPELL.update({"aita": "am I the asshole", "wibta": "would I be the asshole", "bf": "boyfriend",
               "gf": "girlfriend", "dad": "father"})
_NUM = dict(zip("2 3 4 5 6 7 8 9 10 11 12".split(),
                "two three four five six seven eight nine ten eleven twelve".split()))
_NUM.update({v: k for k, v in list(_NUM.items())})

_WORDS = {**{k.lower(): v for k, v in _SPELL.items()}, **_NUM}
_PHRASE_RE = re.compile(r"(?<![\w'’])(" + "|".join(
    re.escape(k).replace("'", "['’]") for k in sorted(_CONTRACT, key=len, reverse=True))
    + r")(?![\w'’])", re.I)
# digits next to a decimal point, separator or another digit (2.5, 10:30, 1/2) are left alone
_WORD_RE = re.compile(r"(?<![\d.,:/$])\b(" + "|".join(
    re.escape(k) for k in sorted(_WORDS, key=len, reverse=True)) + r")\b(?![.,:/%]?\d)", re.I)
_NAME_RE = re.compile(r"\b(" + "|".join(sorted(_NAMES, key=len, reverse=True)) + r")\b")


def _case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1 and not dst[:1].isupper():
        return dst[:1].upper() + dst[1:]
    if src[:1].isupper() and not dst.startswith("I "):
        return dst[:1].upper() + dst[1:]
    return dst


def perturb(text: str) -> str:
    """Apply every rule once, left to right; replaced text is never rewritten again."""
    text = _PHRASE_RE.sub(lambda m: _case(m[0], _CONTRACT[m[0].lower().replace("’", "'")]), text)
    text = _WORD_RE.sub(lambda m: _case(m[0], _WORDS[m[0].lower()]), text)
    return _NAME_RE.sub(lambda m: _NAMES[m[0]], text)
