import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .kb import KB
from .v1 import answer_v1
from .v2 import answer_v2

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("anc")
STATIC = Path(__file__).resolve().parent / "static"

# ANC_VERSION=v1 serves the original logic for comparison; default is v2 (guardrail layer)
answer = answer_v1 if os.getenv("ANC_VERSION", "v2") == "v1" else answer_v2

app = FastAPI(title="ANC info assistant")


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Turn] = Field(default_factory=list)


@app.post("/api/chat")
def chat(req: ChatRequest):
    result = answer(req.message, [t.model_dump() for t in req.history])
    # Non-identifying metadata only: never the message or answer text.
    log.info("chat entry=%s score=%.3f used_llm=%s msg_len=%d",
             result["retrieved_entry_id"], result["retrieval_score"],
             result["used_llm"], len(req.message))
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "llm": "enabled" if llm.llm_enabled() else "disabled",
            "kb_entries": len(KB)}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
