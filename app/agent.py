"""The agent loop: plan -> call tools -> observe -> repeat, with guardrails."""
import asyncio
import json
from typing import Any, AsyncIterator

from .llm import LLM
from .session import Session
from .tools import APPROVAL_REQUIRED, TOOL_SCHEMAS, ToolError, result_for_model

MAX_STEPS = 8
APPROVAL_TIMEOUT_S = 300

SYSTEM_PROMPT = """You are a careful data analyst agent working on the user's uploaded data in a read-only DuckDB database.

Workflow:
1. Call list_tables, then describe_table on every table you will use. Never guess column names.
2. Break the question into steps. Run SQL to compute answers; do not do arithmetic in your head.
3. If a query errors, read the error, fix the SQL and retry (do not repeat the same query).
4. Use make_chart when a visual would help (trends, comparisons, distributions).
5. Use save_view only if the user asks to save/reuse something. It needs human approval and may be denied; respect a denial.
6. Finish with a concise answer: lead with the finding, give the key numbers, mention caveats (missing data, assumptions).

Rules: only answer from the data. If the data cannot answer the question, say so. Be brief."""


def _sse(event: str, data: dict) -> dict:
    return {"event": event, "data": data}


async def run_agent(session: Session, user_message: str, llm: LLM) -> AsyncIterator[dict[str, Any]]:
    """Yields UI events: step, thought, tool_call, tool_result, chart, approval_required, final, error."""
    snapshot = len(session.messages)
    session.messages.append({"role": "user", "content": user_message})
    try:
        async for ev in _loop(session, llm):
            yield ev
    except BaseException:
        # Client disconnected / cancelled mid-turn: drop the half-finished turn so the
        # history never contains a tool_use without its tool_result (the API rejects that).
        del session.messages[snapshot:]
        raise


async def _loop(session: Session, llm: LLM) -> AsyncIterator[dict[str, Any]]:
    for step in range(1, MAX_STEPS + 1):
        yield _sse("step", {"n": step, "max": MAX_STEPS})
        try:
            resp = await llm.complete(SYSTEM_PROMPT, session.messages, TOOL_SCHEMAS)
        except Exception as e:  # noqa: BLE001
            yield _sse("error", {"message": f"LLM call failed: {type(e).__name__}: {e}"})
            return

        session.messages.append({"role": "assistant", "content": resp.content})
        texts = [b["text"] for b in resp.content if b["type"] == "text" and b["text"].strip()]
        tool_uses = [b for b in resp.content if b["type"] == "tool_use"]

        if not tool_uses:
            yield _sse("final", {"text": "\n".join(texts) or "(no answer)"})
            return
        for t in texts:
            yield _sse("thought", {"text": t})

        results = []
        for tu in tool_uses:
            name, args, call_id = tu["name"], tu["input"], tu["id"]
            yield _sse("tool_call", {"id": call_id, "name": name, "input": args})

            if name in APPROVAL_REQUIRED:
                fut = session.request_approval(call_id)
                yield _sse("approval_required", {"id": call_id, "name": name, "input": args})
                try:
                    approved = await asyncio.wait_for(fut, APPROVAL_TIMEOUT_S)
                except asyncio.TimeoutError:
                    approved = False
                finally:
                    session.pending.pop(call_id, None)
                if not approved:
                    msg = "The user denied this action. Do not retry it; continue without it."
                    results.append({"type": "tool_result", "tool_use_id": call_id, "content": msg, "is_error": True})
                    yield _sse("tool_result", {"id": call_id, "ok": False, "preview": msg})
                    continue

            try:
                out = await asyncio.to_thread(session.tools.execute, name, args)
                content, ok = result_for_model(out), True
                if "chart" in out:
                    yield _sse("chart", out["chart"])
                preview = out.get("message") or json.dumps(out, default=str)[:600]
            except ToolError as e:
                content, ok, preview = f"Error: {e}", False, f"Error: {e}"
            except Exception as e:  # noqa: BLE001 - never crash the loop on a tool bug
                content, ok, preview = f"Internal tool error: {type(e).__name__}", False, f"Internal tool error: {type(e).__name__}"

            res = {"type": "tool_result", "tool_use_id": call_id, "content": content}
            if not ok:
                res["is_error"] = True
            results.append(res)
            yield _sse("tool_result", {"id": call_id, "ok": ok, "preview": preview})

        session.messages.append({"role": "user", "content": results})

    yield _sse("final", {"text": f"I stopped after {MAX_STEPS} steps without a final answer. Try a narrower question."})
