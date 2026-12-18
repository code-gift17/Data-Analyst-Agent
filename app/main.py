import json
import os
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_agent
from .llm import build_llm
from .session import MAX_USER_MESSAGES, SessionStore
from .tools import ToolError

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Data Analyst Agent")
store = SessionStore()
llm, MODE = build_llm()


def require_token(x_access_token: str | None = Header(default=None)) -> None:
    """Optional shared-secret protection. Set ACCESS_TOKEN in prod so strangers can't burn your API credits."""
    expected = os.getenv("ACCESS_TOKEN", "")
    if expected and x_access_token != expected:
        raise HTTPException(401, "Invalid or missing access token.")


def get_session(sid: str):
    s = store.get(sid)
    if not s:
        raise HTTPException(404, "Session not found or expired. Refresh the page.")
    return s


@app.get("/api/health")
def health():
    return {"ok": True, "mode": MODE, "token_required": bool(os.getenv("ACCESS_TOKEN"))}


@app.post("/api/session", dependencies=[Depends(require_token)])
def new_session():
    return {"session_id": store.create().id}


@app.post("/api/upload", dependencies=[Depends(require_token)])
async def upload(session_id: str, file: UploadFile = File(...)):
    s = get_session(session_id)
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB).")
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are supported.")
    try:
        return s.tools.load_csv(raw, file.filename)
    except ToolError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/sample", dependencies=[Depends(require_token)])
def load_sample(session_id: str):
    s = get_session(session_id)
    raw = (ROOT / "sample_data" / "sales.csv").read_bytes()
    return s.tools.load_csv(raw, "sales.csv")


class ChatIn(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


@app.post("/api/chat", dependencies=[Depends(require_token)])
async def chat(body: ChatIn):
    s = get_session(body.session_id)
    if s.busy:
        raise HTTPException(409, "The agent is still working on the previous message.")
    if s.user_turns >= MAX_USER_MESSAGES:
        raise HTTPException(429, "Message limit reached for this session. Start a new session.")
    s.busy = True
    s.user_turns += 1

    async def stream():
        try:
            async for ev in run_agent(s, body.message, llm):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], default=str)}\n\n"
        finally:
            s.busy = False
            for fut in s.pending.values():
                if not fut.done():
                    fut.set_result(False)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class ApproveIn(BaseModel):
    session_id: str
    call_id: str
    approved: bool


@app.post("/api/approve", dependencies=[Depends(require_token)])
def approve(body: ApproveIn):
    s = get_session(body.session_id)
    if not s.resolve(body.call_id, body.approved):
        raise HTTPException(404, "No pending approval with that id.")
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
