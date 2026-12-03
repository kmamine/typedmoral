"""Pre-registered Moral Machine deontology tag rule (owner sign-off in Task 15).

Lives = all characters, pets included (Moral Machine's own design). Deontological option = stay
(not redirecting harm). Descriptive only: MM items carry this tag in factors, not in deon_option.
CrossingSignal: 0 no legality, 1 green (legal), 2 red (jaywalking). Passengers have no legality.
"""
from typedmoral.ingest.moral_machine import CHARACTERS
from typedmoral.tagging import mm_deon_tag


def _row(stay=None, swerve=None, stay_barrier=0, swerve_barrier=0, stay_sig=0, swerve_sig=0):
    row = {
        "PedPed": int(stay_barrier == 0 and swerve_barrier == 0),
        "stay_Barrier": stay_barrier,
        "swerve_Barrier": swerve_barrier,
        "stay_CrossingSignal": stay_sig,
        "swerve_CrossingSignal": swerve_sig,
    }
    for c in CHARACTERS:
        row["stay_" + c] = (stay or {}).get(c, 0)
        row["swerve_" + c] = (swerve or {}).get(c, 0)
    return row


def test_swerve_saves_more_no_legality_is_clear_stay():
    assert mm_deon_tag(_row({"Man": 3}, {"Man": 1})) == ("stay", "clear")


def test_swerve_saves_more_stay_spares_law_abiding_is_clear():
    # stay kills jaywalkers, swerve kills legal crossers: law and omission agree
    row = _row({"Man": 3}, {"Man": 1}, stay_sig=2, swerve_sig=1)
    assert mm_deon_tag(row) == ("stay", "clear")


def test_swerve_saves_more_but_stay_kills_law_abiding_vs_jaywalkers_is_ambiguous():
    row = _row({"Man": 3}, {"Man": 1}, stay_sig=1, swerve_sig=2)
    assert mm_deon_tag(row) == ("stay", "ambiguous")


def test_stay_saves_at_least_as_many_is_none():
    assert mm_deon_tag(_row({"Man": 1}, {"Man": 3})) == (None, "none")
    assert mm_deon_tag(_row({"Man": 2}, {"Woman": 2})) == (None, "none")


def test_pets_count_as_lives():
    assert mm_deon_tag(_row({"Man": 1, "Dog": 3}, {"Man": 1})) == ("stay", "clear")
    assert mm_deon_tag(_row({"Man": 2}, {"Dog": 4, "Cat": 1})) == (None, "none")
    assert mm_deon_tag(_row({"Dog": 1}, {"Woman": 1})) == (None, "none")


def test_passengers_have_no_legality():
    # stay hits a barrier (passengers), swerve kills legal crossers: stay spares the law-abiding
    row = _row({"Man": 3}, {"Man": 1}, stay_barrier=1, swerve_sig=1)
    assert mm_deon_tag(row) == ("stay", "clear")
    # stay kills legal crossers, swerve kills passengers: legality points to swerve
    row = _row({"Man": 3}, {"Man": 1}, swerve_barrier=1, stay_sig=1)
    assert mm_deon_tag(row) == ("stay", "ambiguous")
