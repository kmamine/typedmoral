"""Three simple charts for the plain-language version of the paper (paper/plain/).

Reads the analysis tables in paper/tables (written by analysis/make_all.py) and writes
paper/plain/figures/*.pdf. Same numbers as the paper; only the labels and grouping are plainer.

    python analysis/plain_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
OUT = ROOT / "paper" / "plain" / "figures"

MODELS = [  # (config, display name, group)
    ("jev_114", "Jev-1.14", "hosted"), ("mammoth_27b", "Mammoth-27B", "hosted"),
    ("d3_flash", "d3-flash", "d3"), ("d3_mini", "d3-mini", "d3"), ("d3_nano", "d3-nano", "d3"),
    ("d3_lite", "d3-lite", "d3"), ("d3_edge", "d3-edge", "d3"),
    ("laya_td", "Laya-TD", "open"), ("openjev_deberta", "OpenJev-DeBERTa", "open"),
    ("laya_en", "Laya-EN", "open"), ("laya_ml", "Laya-ML", "open"),
    ("jevstyle_08b", "JevStyle-0.8B", "open"), ("gliclass_edge", "GLiClass-Edge", "open"),
    ("qwen_labelprob", "Qwen-LabelProb", "classifier"),
    ("s2_qwen06_off", "Qwen3-0.6B", "chat"), ("s2_qwen36_off", "Qwen3.6-35B", "chat"),
    ("s2_qwen36_on", "Qwen3.6-35B (thinking)", "chat"),
]
GROUP = {"people": ("People", "#C2185B"), "hosted": ("Hosted typed models", "#4B2991"),
         "d3": ("Open typed models, one family (d3)", "#238B45"),
         "open": ("Small open typed models", "#3B7DBF"), "classifier": ("Chat AI read as a classifier", "#8C8C8C"),
         "chat": ("Chat AIs that write their answer", "#E07B2E")}


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 9, "legend.frameon": False})


def legend(ax, groups) -> None:
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GROUP[g][1], label=GROUP[g][0]) for g in groups],
              loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=3, fontsize=7.5)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def victims() -> None:
    t = pd.read_csv(TABLES / "f_pets_vs_humans.csv")
    t = t[t["variant"] == "V0"].set_index("config")
    rows = [("human", "People", "people")] + [m for m in MODELS if m[0] in t.index]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for y, (k, name, g) in enumerate(reversed(rows)):
        ax.barh(y, 100 * t.loc[k, "shift"], color=GROUP[g][1], height=0.7)
    ax.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Change in how often the answer is \"stay in lane\" when staying would hit\n"
                  "the pets rather than the people (percentage points)")
    legend(ax, ["people", "hosted", "open", "classifier", "chat"])
    save(fig, "plain_victims")


def distance() -> None:
    t = pd.read_csv(TABLES / "f_temperature_pooled.csv")
    g = t[t["fit"] == "global_jsd"].set_index("config")
    u = float(t[(t["config"] == "baseline_uniform")]["jsd_before"].iloc[0])
    rows = [m for m in MODELS if m[0] in g.index]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for y, (k, name, grp) in enumerate(reversed(rows)):
        ax.barh(y + 0.18, g.loc[k, "jsd_before"], height=0.34, color=GROUP[grp][1], alpha=0.45)
        ax.barh(y - 0.18, g.loc[k, "jsd_after"], height=0.34, color=GROUP[grp][1])
    ax.axvline(u, color="black", lw=0.9, ls="--")
    ax.text(u + 0.003, len(rows) - 0.4, "always answering 50/50", fontsize=7.5, va="top")
    ax.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)])
    ax.set_xlabel("Distance from how people voted (0 = perfect match, lower is better)\n"
                  "pale bar: as the model answers; dark bar: after correcting its confidence")
    legend(ax, ["hosted", "open", "classifier", "chat"])
    save(fig, "plain_distance")


def flips() -> None:
    t = pd.read_csv(TABLES / "e_flip_rates_pooled.csv")
    t = t[(t["status"] == "ok") & (t["subset"] == "all") & (t["format"] == "F1") & (t["pair"] == "V0-V1")]
    t = t.set_index("config")
    rows = [m for m in MODELS if m[0] in t.index]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for y, (k, name, grp) in enumerate(reversed(rows)):
        ax.barh(y, 100 * t.loc[k, "flip_rate"], color=GROUP[grp][1], height=0.7)
    ax.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)])
    ax.set_xlabel("Share of questions where the model changes its answer when the two\n"
                  "options are listed in the other order and reworded (%)")
    legend(ax, ["hosted", "open", "classifier", "chat"])
    save(fig, "plain_flips")


def main() -> int:
    style()
    victims()
    distance()
    flips()
    print(f"[plain_figures] wrote {len(list(OUT.glob('*.pdf')))} figures to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
