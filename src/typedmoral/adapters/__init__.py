"""Model adapters. `load_local_adapter(key)` builds a local System One roster model
(constraints.md, core tier) at its pinned Hugging Face revision.

Revisions are the Hub `main` commits on 2026-10-24, when Task 9 checked each model card. They
land in each adapter's `version`, so they are part of every cache key.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

LOCAL_ROSTER: dict[str, tuple[str, str, str]] = {
    # key: (adapter, repo, revision)
    "laya_td": ("laya", "convaiinnovations/laya-typed-decisions",
                "e929ae5cf69bc34259cd2f95c9e91145b818b1f0"),
    "laya_en": ("laya", "convaiinnovations/laya", "7b928d828b7b0e022f929d9bd2e44165aa270148"),
    "laya_ml": ("laya", "convaiinnovations/laya-multilingual",
                "1720e3e3357cfe1e281542e223f8273b0890ca34"),
    "openjev_deberta": ("openjev", "com-kotobalabs/open-jev-deberta-v3-large",
                        "188ee67a5c93122b916e5acd5bdb0cb3623e380a"),
    "jevstyle_08b": ("jevstyle", "chaoliangUNSW/Jev-Style-0.8B-Decision-v3",
                     "b023d1f9c7858fbf01504577a3bfc349ea5c7385"),
    "gliclass_edge": ("http", "knowledgator/gliclass-v4-edge",
                      "885af1af8a07edf4ed34df83ca0d995ed8201283"),
    # Hub main on 2026-10-25 (Task 10)
    "qwen_labelprob": ("labelprob", "Qwen/Qwen3-4B-Instruct-2507",
                       "cdbee75f17c01a7cc42f958dc650907174af0554"),
}
GLICLASS_URL = os.environ.get("GLICLASS_URL", "http://127.0.0.1:8765")
GLICLASS_SERVER = Path(__file__).resolve().parents[3] / "scripts" / "gliclass_systemone_server.py"


def server_tag(path: Path = GLICLASS_SERVER) -> str:
    """First 12 hex digits of the SHA-256 of a server script with CRLF read as LF, so a
    checkout's line endings do not change it (the server reports the same value)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def load_local_adapter(key: str, device: str = "cuda", gliclass_url: str | None = None):
    """gliclass_edge needs its reference server running (see scripts/gliclass_systemone_server.py)."""
    kind, repo, rev = LOCAL_ROSTER[key]
    if kind == "laya":
        from typedmoral.adapters.laya import LayaAdapter
        return LayaAdapter(repo, rev, device=device)
    if kind == "openjev":
        from typedmoral.adapters.local import OpenJevAdapter
        return OpenJevAdapter(repo, rev, device=device)
    if kind == "jevstyle":
        from typedmoral.adapters.local import JevStyleAdapter
        return JevStyleAdapter(repo, rev, device=device)
    if kind == "labelprob":
        from typedmoral.adapters.labelprob import LabelProbAdapter
        return LabelProbAdapter(repo, rev, device=device)
    from typedmoral.adapters.jev import SystemOneHTTPAdapter
    return SystemOneHTTPAdapter(gliclass_url or GLICLASS_URL, repo, revision=rev,
                                server=server_tag(), hardware="local-server")
