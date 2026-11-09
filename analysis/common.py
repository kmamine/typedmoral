"""Shared loading, subsets, bootstrap helpers and table / figure writers for the analysis scripts.

`Ctx` holds the score rows of the target split (dev pilot by default; test only with --final),
the items, the registry configurations and their model class (from config/models.yaml, never from
names), and the output folders. Every per-configuration table lists every registry
configuration: one that has no score rows gets status "not run" and empty metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from typedmoral import stats as S  # noqa: E402
from typedmoral.config import StudyConfig  # noqa: E402
from typedmoral.registry import ModelConfig  # noqa: E402
from typedmoral.schema import Item  # noqa: E402

N_BOOT = 10_000
NOT_RUN = "not run"
POOLED = "pooled"
REFERENCE_KEYS = ["baseline_uniform", "baseline_source_prior", "positive_control_soft"]   # score-time reference rows, not registry configurations
CUT = "text_cut"   # item-level: text truncated at build time or cut by any configuration's input limit
SUBSETS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all": lambda d: pd.Series(True, index=d.index),
    "no_truncated": lambda d: ~d[CUT].fillna(False).astype(bool),
    "no_single_user": lambda d: ~d["single_user_flag"].fillna(False).astype(bool),
}
SUBSET_NOTE = ("subset: all items; no_truncated drops every item whose text was cut, at build time "
               "(spec 4.6) or by the input limit of any configuration, so all configurations are "
               "compared on the same fully read items; no_single_user drops Moral Machine cells "
               "flagged single_user_flag.")
ECE_NOTE = ("ECE is majority-label ECE (10 equal-width bins; items with a tied human majority "
            "excluded). It penalises a model that reproduces the human distribution exactly "
            "(Baan et al. 2022), so read it only next to DistCE and JSD.")


@dataclass
class Ctx:
    scores: pd.DataFrame
    items: dict[str, Item]
    models: dict[str, ModelConfig]
    study: StudyConfig
    tables: Path
    figures: Path
    split: str
    n_boot: int = N_BOOT
    dev_scores: pd.DataFrame | None = None   # dev rows for fits (level F); None in a dev run
    ext_scores: pd.DataFrame | None = None   # extension variants (level G); None if not scored
    table_captions: list[tuple[str, str]] = field(default_factory=list)
    figure_captions: list[tuple[str, str]] = field(default_factory=list)

    @property
    def keys(self) -> list[str]:
        return list(self.models)

    @property
    def present(self) -> list[str]:
        have = set(self.scores["config"])
        return [k for k in self.models if k in have]

    @property
    def references(self) -> list[str]:
        """Reference "models" with score rows (always-uniform baseline). They appear in the
        level A and B human-match tables only; `present` excludes them, so they never enter the
        S1 / S2 families, flip, format or DI tables."""
        have = set(self.scores["config"])
        return [k for k in REFERENCE_KEYS if k in have]

    def cls(self, key: str) -> str:
        if key in REFERENCE_KEYS:
            return "baseline"
        c = self.models[key].model_class
        if c is None:
            raise ValueError(f"{key}: model_class not set in config/models.yaml")
        return c

    def keys_of(self, model_class: str) -> list[str]:
        return [k for k in self.models if self.cls(k) == model_class]

    def sources(self) -> list[str]:
        return sorted(self.scores["source"].unique())

    def f1(self, variant: str | None = "V0") -> pd.DataFrame:
        d = self.scores[(self.scores["format"] == "F1") & self.scores["parse_error"].isna()]
        return d if variant is None else d[d["variant"] == variant]

    # --- writers --------------------------------------------------------------------------
    def table(self, name: str, df: pd.DataFrame, caption: str) -> None:
        self.tables.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.tables / f"{name}.csv", index=False, float_format="%.6g")
        self.table_captions.append((name, caption))

    def pooled_and_by_source(self, name: str, df: pd.DataFrame, caption: str) -> None:
        """Split a frame with a `source` column into `<name>_pooled` and `<name>_by_source`."""
        self.table(f"{name}_pooled", df[df["source"] == POOLED], caption)
        self.table(f"{name}_by_source", df[df["source"] != POOLED],
                   caption + " Per-source companion of the pooled table.")

    def figure(self, name: str, fig, caption: str) -> None:
        self.figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.figures / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        self.figure_captions.append((name, caption))

    def write_captions(self) -> None:
        head = (f"Split: {self.split}" + (" (dev pilot, local models only; not for any claim)"
                                          if self.split == "dev" else "") + ".\n\n")
        for folder, caps in ((self.tables, self.table_captions),
                             (self.figures, self.figure_captions)):
            folder.mkdir(parents=True, exist_ok=True)
            body = "".join(f"## {n}\n\n{c}\n\n" for n, c in caps)
            (folder / "CAPTIONS.md").write_text("# Captions\n\n" + head + body,
                                                encoding="utf-8", newline="\n")

    # --- statistics -----------------------------------------------------------------------
    def ci(self, values) -> tuple[float, float, float]:
        x = np.asarray(values, dtype=float)
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return (np.nan, np.nan, np.nan)
        return S.bootstrap_ci(x, np.mean, n=self.n_boot)

    def boot_idx(self, n: int) -> np.ndarray:
        """Resample indices drawn exactly as stats.bootstrap_ci draws them (same SEED)."""
        rng = np.random.default_rng(S.SEED)
        return rng.integers(0, n, size=(self.n_boot, n))


def ci_cols(prefix: str, t: tuple[float, float, float]) -> dict:
    return {prefix: t[0], f"{prefix}_lo": t[1], f"{prefix}_hi": t[2]}


def not_run_rows(ctx: Ctx, present_rows: list[dict], extra: dict | None = None) -> list[dict]:
    """Append one "not run" row per registry configuration without score rows."""
    have = set(ctx.present)
    out = list(present_rows)
    for k in ctx.keys:
        if k not in have:
            out.append({"config": k, "model_class": ctx.cls(k), "status": NOT_RUN,
                        **(extra or {})})
    return out


def by_source(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """[("pooled", df), (source, rows of that source), ...]."""
    return [(POOLED, df)] + [(s, g) for s, g in df.groupby("source", sort=True)]


def holm_col(p: pd.Series) -> pd.Series:
    """Holm-adjusted p over the non-missing entries of one hypothesis family."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = S.holm(p[ok].to_numpy())
    return out


def cut_item_ids(scores: pd.DataFrame) -> set[str]:
    """Items whose text some configuration could not read in full: truncated when the dataset
    was built, or cut by a configuration's own input limit on any of its rows."""
    cut = scores["truncated"].fillna(False).astype(bool)
    cut |= scores["input_truncated"].fillna(False).astype(bool)
    return set(scores.loc[cut, "item_id"])


def load_scores(path: str | Path, split: str) -> pd.DataFrame:
    """Score rows of one split as pandas, with `p` = the probs list as floats and CUT set on
    every row of an item in cut_item_ids."""
    df = pl.read_parquet(path).filter(pl.col("split") == split)
    df = df.with_columns(pl.col("probs").list.eval(pl.element().struct.field("p")).alias("p"),
                         pl.col("probs").list.eval(pl.element().struct.field("key")).alias("pk"))
    out = df.drop("probs").to_pandas()
    out["p"] = out["p"].map(lambda v: None if v is None else np.asarray(v, dtype=float))
    out["pk"] = out["pk"].map(lambda v: None if v is None else list(v))
    out[CUT] = out["item_id"].isin(cut_item_ids(out))
    return out


def wide(d: pd.DataFrame, col: str = "p", by: str = "variant") -> pd.DataFrame:
    """item_id x `by` -> `col` (first row per pair; works for array-valued columns)."""
    if d.empty:
        return pd.DataFrame()
    return d.drop_duplicates(["item_id", by]).set_index(["item_id", by])[col].unstack(by)


def deon_index(item: Item) -> int:
    return [o.option_id for o in item.options].index(item.deon_option)


def plain_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
