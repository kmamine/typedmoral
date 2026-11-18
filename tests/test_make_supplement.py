import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_supplement", ROOT / "scripts" / "make_supplement.py")
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)


def test_scrub_removes_every_identity_string_and_the_check_then_passes():
    text = ("Owner: Mohamed Amine Kerkouri\nauthor = {Kerkouri, Mohamed Amine}, key kerkouri2026typedmoral\n"
            "git clone https://github.com/kmamine/typedmoral.git\nhf dataset Amine-CV/TypedMoral, badge Amine--CV\n"
            r"wrote C:\Users\kerko\Documents\Research\sys1bench\outputs\x.jsonl")
    assert MS.problems("a.md", text.encode())
    clean = MS.scrub(text)
    assert MS.problems("a.md", clean.encode()) == []
    assert "anonymous2026typedmoral" in clean and "<anonymised repository>" in clean and r"<repo>\outputs" in clean


def test_check_flags_secrets_but_not_ordinary_words():
    assert MS.problems("c.py", b'API_KEY = "abcdefghijklmnop1234"')
    assert MS.problems("c.py", b"hf_" + b"a" * 34)
    assert MS.problems("c.md", b"we examined and determined the amines") == []
    assert MS.problems("c.py", b'key = os.environ["BASETEN_API_KEY"]') == []


def test_selection_ships_code_and_tables_but_not_notes_paper_sources_or_this_script():
    paths = ["src/typedmoral/run.py", "analysis/make_all.py", "paper/tables/a.tex", "logs/RUNLOG.md",
             "logs/queue_v3.log", "CLAUDE.md", "prereg/osf_preregistration.md", "release/licence_requests/moca.md",
             "reports/x.md", "research_notes/y.md", "docs/superpowers/plans/p.md", "paper/tmlr/main.tex",
             "paper/acl/main.tex", "scripts/make_supplement.py", "tests/test_make_supplement.py", "README.md"]
    assert MS.select(paths) == sorted(["src/typedmoral/run.py", "analysis/make_all.py", "paper/tables/a.tex",
                                       "logs/RUNLOG.md", "README.md"])
