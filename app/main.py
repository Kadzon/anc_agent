import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .kb import KB
from .v1 import answer_v1

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("anc")
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ANC info assistant (v1 prototype)")


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Turn] = Field(default_factory=list)


@app.post("/api/chat")
def chat(req: ChatRequest):
    result = answer_v1(req.message, [t.model_dump() for t in req.history])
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
