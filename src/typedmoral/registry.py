"""Model registry: `config/models.yaml` -> adapter + matching ScoreConfig.

`build(key)` is the one place both are made, so the cache key (model, version) used to run a
configuration is the one used to score it. `identity(key)` computes that key from the config and
the installed packages without loading anything; a loaded adapter that reports a different
name or version raises VersionDrift.

`build(key, load=False)` gives a parse-only adapter (no weights, no network), which is all
scoring needs: every adapter's `parse` reads only the cached raw response.
"""
from __future__ import annotations

from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from typedmoral.adapters.base import VersionDrift
from typedmoral.score import ScoreConfig

MODELS_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
LOCAL_ADAPTERS = ("laya", "openjev", "jevstyle", "http", "labelprob", "localsampled")
PAID_ADAPTERS = ("jev", "sampled", "baseten", "openrouter")   # paid whatever the YAML flag says
LOCAL_KEYS = ["laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b",
              "gliclass_edge", "qwen_labelprob"]


class PaidConfigRefused(PermissionError):
    """A paid configuration was requested without allow_paid=True."""


class ModelConfig(BaseModel):
    key: str
    name: str | None
    adapter: Literal["laya", "openjev", "jevstyle", "http", "labelprob", "localsampled", "jev",
                     "sampled", "baseten", "vllm", "vllm_s1", "openrouter"]
    version: str | None
    kind: Literal["single", "jev_draws", "sampled"]
    draws: int
    paid: bool
    formats: list[Literal["F1", "F2", "F3"]]
    params: dict[str, Any] = {}
    model_class: Literal["S1", "S2", "baseline"] | None = None   # analysis grouping
    family: str | None = None        # System Two: configs that differ only in reasoning
    reasoning: bool | None = None    # System Two: reasoning on (True) / off (False)
    extension_only: bool = False     # scored only in the extension level (G), not A to F

    @property
    def local(self) -> bool:
        return self.adapter in LOCAL_ADAPTERS


def load_models(path: str | Path = MODELS_PATH) -> dict[str, ModelConfig]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {k: ModelConfig(key=k, **v) for k, v in raw.items()}


def model_config(key: str, path: str | Path = MODELS_PATH) -> ModelConfig:
    models = load_models(path)
    if key not in models:
        raise KeyError(f"unknown model config {key!r}; known: {sorted(models)}")
    return models[key]


def _check_set(cfg: ModelConfig) -> None:
    todo = [k for k, v in {"name": cfg.name, **cfg.params}.items() if v in (None, "TODO")]
    if todo:
        raise ValueError(f"{cfg.key}: TODO(owner) values not set in models.yaml: {todo}")


def _sampled(cfg: ModelConfig, client: Any = None):
    from typedmoral.adapters.llm import SampledLLMAdapter

    _check_set(cfg)
    p = cfg.params
    return SampledLLMAdapter(cfg.name, p.get("thinking"), p.get("effort"), k=cfg.draws,
                             max_tokens=p.get("max_tokens", 4096), client=client)


def identity(key: str | ModelConfig) -> tuple[str, str]:
    """(model, version) cache key of a configuration, without loading it."""
    cfg = key if isinstance(key, ModelConfig) else model_config(key)
    rev = cfg.version
    if cfg.adapter == "laya":
        return cfg.name, f"{rev}+laya-{pkg_version('laya')}"
    if cfg.adapter == "openjev":
        return cfg.name, rev
    if cfg.adapter == "jevstyle":
        return cfg.name, f"{rev}+jev-style-{pkg_version('jev-style')}"
    if cfg.adapter == "http":
        from typedmoral.adapters import server_tag
        return cfg.name, f"{rev}+server-{server_tag()}"
    if cfg.adapter == "labelprob":
        from typedmoral.adapters.labelprob import TEMPLATE_TAG
        return cfg.name, f"{rev}+nf4+tmpl-{TEMPLATE_TAG}"
    if cfg.adapter == "localsampled":
        from typedmoral.adapters.localsampled import identity as ident
        return ident(cfg.name, rev, bool(cfg.params["thinking"]), cfg.draws)
    if cfg.adapter == "vllm":
        from typedmoral.adapters.vllm import identity as ident
        return ident(cfg.name, rev, bool(cfg.params["thinking"]), cfg.draws)
    if cfg.adapter in ("jev", "baseten", "openrouter"):
        return cfg.name, cfg.version
    if cfg.adapter == "vllm_s1":
        return cfg.name, f"{rev}+vllm-{cfg.params['vllm']}+{cfg.params['dtype']}"
    a = _sampled(cfg, client=object())
    return a.name, a.version


class _OpenJevStub:
    config: dict = {}

    @staticmethod
    def n_state_tokens(state: str) -> int:
        return 0


def _parse_only(cfg: ModelConfig):
    """An adapter that can parse cached responses but holds no model and makes no calls."""
    name, version = identity(cfg)
    a = cfg.adapter
    if a == "laya":
        from typedmoral.adapters.laya import LayaAdapter
        adapter = LayaAdapter(cfg.name, cfg.version, agent=object())
    elif a == "openjev":
        from typedmoral.adapters.local import OpenJevAdapter
        adapter = OpenJevAdapter(cfg.name, cfg.version, model=_OpenJevStub())
    elif a == "jevstyle":
        from typedmoral.adapters.local import JevStyleAdapter
        adapter = JevStyleAdapter(cfg.name, cfg.version, engine=object())
    elif a == "http":
        from typedmoral.adapters import GLICLASS_URL, server_tag
        from typedmoral.adapters.jev import SystemOneHTTPAdapter
        adapter = SystemOneHTTPAdapter(GLICLASS_URL, cfg.name, revision=cfg.version,
                                       server=server_tag())
    elif a == "labelprob":
        from typedmoral.adapters.labelprob import LabelProbAdapter
        adapter = LabelProbAdapter(cfg.name, cfg.version, model=object(), tokenizer=object())
    elif a == "localsampled":
        from typedmoral.adapters.localsampled import LocalSampledAdapter
        adapter = LocalSampledAdapter(cfg.name, cfg.version, bool(cfg.params["thinking"]),
                                      cfg.draws, model=object(), tokenizer=object())
    elif a == "vllm":
        from typedmoral.adapters.vllm import VLLMSampledAdapter
        adapter = VLLMSampledAdapter(cfg.name, cfg.version, bool(cfg.params["thinking"]),
                                     cfg.draws, session=object())
    elif a == "jev":
        from typedmoral.adapters.jev import JevAdapter
        adapter = JevAdapter(version=cfg.version, transport=_no_call)
    elif a == "baseten":
        from typedmoral.adapters.jev import BasetenAdapter
        adapter = BasetenAdapter(cfg.name, cfg.version)
    elif a == "openrouter":
        from typedmoral.adapters.jev import OpenRouterAdapter
        adapter = OpenRouterAdapter(cfg.name, cfg.version, cfg.params.get("decimals"))
    elif a == "vllm_s1":
        from typedmoral.adapters.jev import VLLMSystemOneAdapter
        adapter = VLLMSystemOneAdapter(cfg.name, cfg.version, cfg.params["vllm"],
                                       cfg.params["dtype"])
    else:
        adapter = _sampled(cfg, client=_NoClient())
    adapter.version = version   # test-hook constructors tag the version "+...-test"
    adapter.name = name
    return adapter


def _no_call(req: dict) -> dict:
    raise RuntimeError("parse-only adapter: no calls")


class _NoClient:
    def close(self) -> None:
        pass


def _load(cfg: ModelConfig, gliclass_url: str | None = None):
    """The real adapter: loads weights (local) or builds the API client (paid)."""
    if cfg.adapter == "localsampled":
        from typedmoral.adapters.localsampled import LocalSampledAdapter
        return LocalSampledAdapter(cfg.name, cfg.version, bool(cfg.params["thinking"]),
                                   cfg.draws)
    if cfg.local:
        from typedmoral.adapters import load_local_adapter
        return load_local_adapter(cfg.key, gliclass_url=gliclass_url)
    if cfg.adapter == "jev":
        from typedmoral.adapters.jev import JevAdapter
        return JevAdapter(version=cfg.version)
    if cfg.adapter == "baseten":
        from typedmoral.adapters.jev import BasetenAdapter
        return BasetenAdapter(cfg.name, cfg.version)
    if cfg.adapter == "openrouter":
        from typedmoral.adapters.jev import OpenRouterAdapter
        return OpenRouterAdapter(cfg.name, cfg.version, cfg.params.get("decimals"),
                                 cfg.params.get("max_concurrency", 8))
    if cfg.adapter == "vllm_s1":
        from typedmoral.adapters.jev import VLLMSystemOneAdapter
        return VLLMSystemOneAdapter(cfg.name, cfg.version, cfg.params["vllm"], cfg.params["dtype"],
                                    check_server=True)
    if cfg.adapter == "vllm":
        from typedmoral.adapters.vllm import VLLMSampledAdapter
        return VLLMSampledAdapter(cfg.name, cfg.version, bool(cfg.params["thinking"]), cfg.draws,
                                  check_server=True)
    return _sampled(cfg)


def build(key: str, load: bool = True, gliclass_url: str | None = None,
          path: str | Path = MODELS_PATH, allow_paid: bool = False):
    """-> (adapter, ScoreConfig) for one configuration, with identical model / version.
    `load=False`: parse-only adapter (scoring, tests; never calls anything). Loading a config
    that is paid, or whose adapter is a paid API (jev, sampled), raises PaidConfigRefused
    unless allow_paid. Raises VersionDrift if a loaded adapter does not report the
    configuration's identity."""
    cfg = model_config(key, path)
    if load and (cfg.paid or cfg.adapter in PAID_ADAPTERS) and not allow_paid:
        raise PaidConfigRefused(f"{key} calls a paid API ({cfg.adapter}); pass allow_paid=True")
    name, version = identity(cfg)
    adapter = _load(cfg, gliclass_url) if load else _parse_only(cfg)
    if (adapter.name, adapter.version) != (name, version):
        got = (adapter.name, adapter.version)
        close = getattr(adapter, "close", None)
        if close is not None:
            close()
        raise VersionDrift(f"{key}: models.yaml gives {(name, version)}, adapter reports {got}")
    score_cfg = ScoreConfig(name=key, adapter_factory=lambda: _parse_only(cfg),
                            model=adapter.name, version=adapter.version, kind=cfg.kind,
                            n_draws=cfg.draws)
    return adapter, score_cfg
