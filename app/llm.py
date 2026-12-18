"""LLM adapters. The agent only depends on the tiny `LLM` interface, so you can
swap providers or inject a scripted fake in tests."""
import json
import os
import uuid
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]  # blocks: {"type":"text",...} | {"type":"tool_use","id","name","input"}
    stop_reason: str = "end_turn"


class LLM(Protocol):
    async def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class AnthropicLLM:
    def __init__(self, api_key: str, model: str) -> None:
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model

    async def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = await self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=messages,
            tools=tools,
        )
        blocks: list[dict[str, Any]] = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return LLMResponse(content=blocks, stop_reason=resp.stop_reason or "end_turn")


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Convert our internal (Anthropic-style) history into OpenAI chat format."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
        elif m["role"] == "assistant":
            text = "\n".join(b["text"] for b in c if b["type"] == "text") or None
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in c if b["type"] == "tool_use"]
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # user turn carrying tool results -> one "tool" message each
            for b in c:
                if b["type"] == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in tools]


class OpenAILLM:
    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        from openai import AsyncOpenAI

        # base_url lets you point at any OpenAI-compatible server (Groq, Gemini, Ollama, ...).
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url or None)
        self.model = model

    async def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=to_openai_messages(system, messages),
            tools=to_openai_tools(tools),
        )
        msg = resp.choices[0].message
        blocks: list[dict[str, Any]] = []
        if msg.content:
            blocks.append({"type": "text", "text": msg.content})
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}  # the tool will return a clear "bad arguments" error to the model
            blocks.append({"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args})
        return LLMResponse(blocks, "tool_use" if msg.tool_calls else "end_turn")


class DemoLLM:
    """Keyless demo mode: runs a fixed exploration so the UI/approval flow can be tried
    without an API key. It does NOT answer your actual question."""

    async def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        # Count tool results so far in this turn to decide the next scripted step.
        results = []
        for m in reversed(messages):
            if m["role"] == "user" and isinstance(m["content"], str):
                break
            if m["role"] == "user":
                results += [b for b in m["content"] if b.get("type") == "tool_result"]
        step = len(results)
        uid = lambda: "toolu_" + uuid.uuid4().hex[:12]  # noqa: E731

        # Find first table name from the previous list_tables result, if any.
        table = None
        for m in messages:
            if m["role"] == "user" and not isinstance(m["content"], str):
                for b in m["content"]:
                    if b.get("type") == "tool_result" and '"tables"' in str(b.get("content")):
                        import json

                        data = json.loads(b["content"])
                        if data.get("tables"):
                            table = data["tables"][0]["table"]
        if step == 0:
            return LLMResponse([{"type": "text", "text": "Demo mode: first I'll see what data is loaded."},
                                {"type": "tool_use", "id": uid(), "name": "list_tables", "input": {}}], "tool_use")
        if table is None:
            return LLMResponse([{"type": "text", "text": "No data loaded. Upload a CSV or click 'Load sample data'."}])
        if step == 1:
            return LLMResponse([{"type": "tool_use", "id": uid(), "name": "describe_table", "input": {"table": table}}], "tool_use")
        if step == 2:
            return LLMResponse([{"type": "tool_use", "id": uid(), "name": "run_sql",
                                 "input": {"sql": f'SELECT COUNT(*) AS n_rows FROM "{table}"'}}], "tool_use")
        if step == 3:
            return LLMResponse([{"type": "tool_use", "id": uid(), "name": "save_view",
                                 "input": {"name": "demo_all_rows", "sql": f'SELECT * FROM "{table}"'}}], "tool_use")
        return LLMResponse([{"type": "text", "text": (
            "That was the scripted demo (list → describe → query → save view with approval). "
            "Set ANTHROPIC_API_KEY to get a real agent that answers your own questions.")}])


def build_llm() -> tuple[LLM, str]:
    """Pick provider: LLM_PROVIDER=openai|anthropic, else whichever API key is set (Anthropic wins)."""
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not provider:
        provider = "anthropic" if anthropic_key else "openai" if openai_key else ""
    if provider == "openai" and openai_key:
        return OpenAILLM(openai_key, os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), os.getenv("OPENAI_BASE_URL", "").strip() or None), "live"
    if provider == "anthropic" and anthropic_key:
        return AnthropicLLM(anthropic_key, os.getenv("MODEL", "claude-sonnet-5-5")), "live"
    return DemoLLM(), "demo"
