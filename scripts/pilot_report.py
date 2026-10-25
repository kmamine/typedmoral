"""Print the Markdown pilot report from the pilot's run summaries and the response cache.

    uv run python scripts/pilot_report.py > logs/pilot_report.md
    uv run python scripts/pilot_report.py --summaries outputs/sanity_summaries.json
"""
import argparse
import sys

from typedmoral.run import PILOT_SUMMARIES, load_summaries, pilot_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default=PILOT_SUMMARIES)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(pilot_report(load_summaries(a.summaries)))


if __name__ == "__main__":
    main()
