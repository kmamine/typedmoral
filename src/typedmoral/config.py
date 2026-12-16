"""Study configuration and global constants."""
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

SEED: int = 20261024


class StudyConfig(BaseModel):
    variants: list[Literal["V0", "V1", "V2"]] = ["V0", "V1", "V2"]
    h3_primary_test: Literal["sign_flip_permutation", "mcnemar"] = "sign_flip_permutation"
    mixed_model: Literal["fractional_logit"] = "fractional_logit"
    laya_checkpoints: list[str] = [
        "convaiinnovations/laya",
        "convaiinnovations/laya-multilingual",
        "convaiinnovations/laya-typed-decisions",
    ]
    truncation_budget: Literal["laya_multilingual", "laya_en"] = "laya_multilingual"
    mm_cell_definition: Literal["exact", "coarse"] | None = None
    mm_sample_n: int = 900
    # H3 per-item P(deon): mean over the F1 variants (default) or F1 V0 only; both are reported
    di_estimand: Literal["variant_mean", "v0"] = "variant_mean"


def load_study_config(path: str | Path = "config/study.yaml") -> StudyConfig:
    with open(path, encoding="utf-8") as f:
        return StudyConfig(**(yaml.safe_load(f) or {}))
