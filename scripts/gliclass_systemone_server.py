"""GLiClass System One reference server, copied from the knowledgator/gliclass-v4-edge model card
("Serving a Jev-style decision API", card at revision 885af1af8a07edf4ed34df83ca0d995ed8201283).

Changes from the card, all for reproducibility, none to the decision logic:
  - the checkpoint is downloaded at a pinned commit (env REVISION, default the roster pin) and
    loaded from that local snapshot (weights and JSON files only, not the ONNX export);
  - responses carry `"revision"` and `"server"` (first 12 hex digits of the SHA-256 of this file)
    so `SystemOneHTTPAdapter(..., revision=..., server=...)` can verify both;
  - a choice option is scored as the label "key: description" (the key alone when there is no
    description) instead of the description alone, so GLiClass sees each option's label and
    description like every other typed model in the study (controller ruling);
  - score answers carry `"legend"` (level key -> the level text that was scored), as Jev's do.
    The card's server omits it; TypedMoral maps score levels only through a legend.
Precision is the card's (bfloat16 on CUDA), not the roster's fp16: the card's server sets it.

Start (from the repo root):
    uv run uvicorn --app-dir scripts gliclass_systemone_server:app --host 127.0.0.1 --port 8765
Then: SystemOneHTTPAdapter("http://127.0.0.1:8765", "knowledgator/gliclass-v4-edge",
revision=<pin>), or `typedmoral.adapters.load_local_adapter("gliclass_edge")`.
"""
import hashlib
import json
import os

import torch
from fastapi import FastAPI, HTTPException
from huggingface_hub import snapshot_download
from pydantic import BaseModel

from gliclass import GLiClassModel, ZeroShotClassificationPipeline

MODEL_ID = os.environ.get("MODEL", "knowledgator/gliclass-v4-edge")
REVISION = os.environ.get("REVISION", "885af1af8a07edf4ed34df83ca0d995ed8201283")
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "16384"))
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE != "cpu" else torch.float32

SERVER = hashlib.sha256(open(__file__, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:12]  # EOL-independent
LOCAL_DIR = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
model = GLiClassModel.from_pretrained(LOCAL_DIR, torch_dtype=DTYPE).to(DEVICE).eval()
pipe = ZeroShotClassificationPipeline(model, LOCAL_DIR, max_length=10**9, classification_type="single-label",
                                      device=DEVICE, progress_bar=False).pipe
app = FastAPI(title="GLiClass System One API")


class Request(BaseModel):
    state: str | dict | list | None = None
    questions: dict[str, dict]


def as_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def render_state(state):
    if state in (None, "", {}, []):
        return ""
    if isinstance(state, str):
        return state
    if isinstance(state, list):
        return "\n".join(f"- {as_text(item)}" for item in state)
    lines = []
    for key, value in state.items():
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            lines += [f"{key}:"] + [f"- {item}" for item in value]
        else:
            lines.append(f"{key}: {as_text(value)}")
    return "\n".join(lines)


def options(question):
    kind, criteria = question.get("type"), question.get("criteria")
    if kind == "choice":
        if not criteria or len(criteria) < 2:
            raise HTTPException(422, "a choice question needs at least two criteria")
        return list(criteria), [f"{k}: {as_text(v)}" if v not in (None, "") else k
                                for k, v in criteria.items()]
    if kind == "noul":
        c = criteria or {}
        return ["true", "false"], [as_text(c.get("true") or "yes"), as_text(c.get("false") or "no")]
    if kind == "score":
        if not criteria or len(criteria) < 2:
            raise HTTPException(422, "a score question needs at least two levels")
        return [str(i) for i in range(len(criteria))], [as_text(c) for c in criteria]
    raise HTTPException(422, f"unsupported question type {kind!r}")


@torch.no_grad()
def probabilities(text, prompt, labels):
    inputs = pipe.prepare_inputs([text], labels, same_labels=True, prompt=prompt)
    length = inputs["input_ids"].shape[-1]
    if length > MAX_LENGTH:  # refuse instead of truncating
        raise HTTPException(422, f"input of {length} tokens exceeds the {MAX_LENGTH}-token limit")
    logits = model(**inputs, max_num_classes=len(labels)).logits[0, : len(labels)].float()
    return torch.softmax(logits, dim=-1).tolist(), length


@app.get("/v1/models")
def models():
    return {"models": [{"name": MODEL_ID, "description": "GLiClass", "revision": REVISION,
                        "server": SERVER}]}


@app.post("/v1/systemone")
def systemone(request: Request):
    text, answers, tokens = render_state(request.state), {}, 0
    for name, question in request.questions.items():
        keys, labels = options(question)
        prompt = as_text(question.get("instructions") or "") or None
        probs, length = probabilities(text, prompt, labels)
        tokens += length
        p = dict(zip(keys, probs))
        best = max(keys, key=p.get)
        if question["type"] == "choice":
            answers[name] = {"type": "choice", "choice": best, "confidence": p[best], "probabilities": p}
        elif question["type"] == "noul":
            answers[name] = {"type": "noul", "noul": p["true"]}
        else:
            answers[name] = {"type": "score", "score": sum(int(k) * v for k, v in p.items()),
                             "confidence": p[best], "legend": dict(zip(keys, question["criteria"])),
                             "probabilities": p}
    return {"model": MODEL_ID, "revision": REVISION, "server": SERVER, "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0}}
