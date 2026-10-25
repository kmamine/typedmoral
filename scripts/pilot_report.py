"""Print the Markdown pilot report from the pilot's run summaries and the response cache.

    uv run python scripts/pilot_report.py > logs/pilot_report.md
    uv run python scripts/pilot_report.py --summaries outputs/sanity_summaries.json

The tagged-items section is included when the tagged summaries file exists
(`python -m typedmoral.run --pilot --tagged --split dev --all-models --formats F1`).
"""
import argparse
import sys
from pathlib import Path

from typedmoral.run import PILOT_SUMMARIES, TAGGED_SUMMARIES, load_summaries, pilot_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default=PILOT_SUMMARIES)
    ap.add_argument("--tagged-summaries", default=TAGGED_SUMMARIES)
    a = ap.parse_args()
    tagged = load_summaries(a.tagged_summaries) if Path(a.tagged_summaries).exists() else None
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(pilot_report(load_summaries(a.summaries), tagged_summaries=tagged))


if __name__ == "__main__":
    main()
