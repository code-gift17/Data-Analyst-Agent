import asyncio
from pathlib import Path

import pytest

from app.agent import MAX_STEPS, run_agent
from app.llm import LLMResponse
from app.session import Session
from app.sql_guard import SQLRejected, validate_select
from app.tools import DataTools, ToolError

SAMPLE = (Path(__file__).parent.parent / "sample_data" / "sales.csv").read_bytes()


class ScriptedLLM:
    """Plays back a fixed list of responses, like a deterministic fake model."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    async def complete(self, system, messages, tools):
        self.calls += 1
        return self.script.pop(0) if self.script else LLMResponse([{"type": "text", "text": "done"}])


def tu(i, tool, **inp):
    return {"type": "tool_use", "id": f"t{i}", "name": tool, "input": inp}


def make_session():
    s = Session()
    s.tools.load_csv(SAMPLE, "sales.csv")
    return s


async def collect(gen, on_event=None):
    out = []
    async for ev in gen:
        out.append(ev)
        if on_event:
            await on_event(ev)
    return out


# ---------------- SQL guard ----------------
@pytest.mark.parametrize("bad", [
    "DROP TABLE sales", "DELETE FROM sales", "SELECT 1; DROP TABLE sales",
    "COPY sales TO '/tmp/x.csv'", "SELECT * FROM read_csv('/etc/passwd')",
    "ATTACH 'x.db'", "INSERT INTO sales VALUES (1)", "PRAGMA database_list",
    "WITH x AS (SELECT 1) DELETE FROM sales", "",
])
def test_guard_rejects(bad):
    with pytest.raises(SQLRejected):
        validate_select(bad)


def test_guard_allows_normal_and_literals():
    assert validate_select("SELECT * FROM sales WHERE product = 'drop; delete'")
    assert validate_select("with x as (select 1 as a) select * from x;")
    assert validate_select("SELECT replace(region,'N','n') FROM sales -- trailing comment")


def test_engine_has_no_file_access_even_if_guard_bypassed():
    t = DataTools()
    with pytest.raises(Exception):
        t.con.execute("SELECT * FROM read_csv('/etc/passwd')").fetchall()


# ---------------- Tools ----------------
def test_tools_basic():
    t = DataTools()
    t.load_csv(SAMPLE, "sales.csv")
    assert t.execute("list_tables", {})["tables"][0]["rows"] == 600
    d = t.execute("describe_table", {"table": "sales"})
    assert {"name": "region", "type": "VARCHAR"} in d["columns"]
    r = t.execute("run_sql", {"sql": "SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1 ORDER BY 2 DESC"})
    assert r["row_count"] == 4 and not r["truncated"]


def test_tools_errors_are_recoverable():
    t = DataTools()
    t.load_csv(SAMPLE, "sales.csv")
    with pytest.raises(ToolError):
        t.execute("run_sql", {"sql": "SELECT nope FROM sales"})
    with pytest.raises(ToolError):
        t.execute("run_sql", {"sql": "DROP TABLE sales"})
    with pytest.raises(ToolError):
        t.execute("describe_table", {"table": "x; drop"})
    with pytest.raises(ToolError):
        t.execute("make_chart", {"title": "t", "chart_type": "bar", "sql": "SELECT region, region AS r FROM sales", "x": "region", "y": "r"})


def test_row_cap():
    t = DataTools()
    t.load_csv(SAMPLE, "sales.csv")
    r = t.execute("run_sql", {"sql": "SELECT * FROM sales"})
    assert r["row_count"] == 200 and r["truncated"]


# ---------------- Agent loop ----------------
@pytest.mark.asyncio
async def test_multi_step_with_self_correction_and_chart():
    s = make_session()
    llm = ScriptedLLM([
        LLMResponse([{"type": "text", "text": "Let me look."}, tu(1, "list_tables")], "tool_use"),
        LLMResponse([tu(2, "run_sql", sql="SELECT regoin FROM sales")], "tool_use"),  # wrong column
        LLMResponse([tu(3, "run_sql", sql="SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1")], "tool_use"),
        LLMResponse([tu(4, "make_chart", title="Revenue", chart_type="bar",
                        sql="SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1", x="region", y="rev")], "tool_use"),
        LLMResponse([{"type": "text", "text": "East is lowest."}]),
    ])
    evs = await collect(run_agent(s, "revenue by region?", llm))
    kinds = [e["event"] for e in evs]
    assert kinds[-1] == "final" and "chart" in kinds
    failed = [e for e in evs if e["event"] == "tool_result" and not e["data"]["ok"]]
    assert len(failed) == 1  # error surfaced to the model, not a crash
    # history is valid: every tool_use has a matching tool_result
    uses = {b["id"] for m in s.messages if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"}
    res = {b["tool_use_id"] for m in s.messages if m["role"] == "user" and not isinstance(m["content"], str)
           for b in m["content"]}
    assert uses == res


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, False])
async def test_human_in_the_loop(approve):
    s = make_session()
    llm = ScriptedLLM([
        LLMResponse([tu(1, "save_view", name="by_region", sql="SELECT region, SUM(revenue) r FROM sales GROUP BY 1")], "tool_use"),
        LLMResponse([{"type": "text", "text": "ok"}]),
    ])

    async def on_event(ev):
        if ev["event"] == "approval_required":
            assert s.resolve(ev["data"]["id"], approve)

    evs = await collect(run_agent(s, "save it", llm), on_event)
    assert any(e["event"] == "approval_required" for e in evs)
    names = [r["table"] for r in s.tools.execute("list_tables", {})["tables"]]
    assert ("by_region" in names) is approve


@pytest.mark.asyncio
async def test_step_limit():
    s = make_session()
    llm = ScriptedLLM([LLMResponse([tu(i, "list_tables")], "tool_use") for i in range(MAX_STEPS + 5)])
    evs = await collect(run_agent(s, "loop forever", llm))
    assert llm.calls == MAX_STEPS
    assert "stopped after" in evs[-1]["data"]["text"]


@pytest.mark.asyncio
async def test_cancel_mid_turn_keeps_history_valid():
    s = make_session()
    llm = ScriptedLLM([LLMResponse([tu(1, "save_view", name="v", sql="SELECT 1")], "tool_use")])
    gen = run_agent(s, "save", llm)
    async for ev in gen:
        if ev["event"] == "approval_required":
            break
    await gen.aclose()  # simulates the browser tab closing
    assert s.messages == []


# ---------------- OpenAI adapter (format conversion only; no network) ----------------
def test_openai_message_conversion_roundtrip():
    from app.llm import to_openai_messages, to_openai_tools
    from app.tools import TOOL_SCHEMAS

    hist = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "checking"}, tu(1, "run_sql", sql="SELECT 1")]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
    ]
    out = to_openai_messages("SYS", hist)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[2]["tool_calls"][0]["function"]["arguments"] == '{"sql": "SELECT 1"}'
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "ok"}
    tools = to_openai_tools(TOOL_SCHEMAS)
    assert tools[0]["type"] == "function" and tools[2]["function"]["parameters"]["required"] == ["sql"]


def test_provider_selection(monkeypatch):
    from app.llm import DemoLLM, OpenAILLM, build_llm
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    assert isinstance(build_llm()[0], DemoLLM)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm, mode = build_llm()
    assert isinstance(llm, OpenAILLM) and mode == "live"
