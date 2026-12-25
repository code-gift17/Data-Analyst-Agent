"""Streamlit front-end for the Data Analyst Agent.

Same agent loop, tools and guardrails as the FastAPI app (app/), different UI.
Run locally:  streamlit run streamlit_app.py
Streamlit Cloud: set "Main file path" to streamlit_app.py and put your keys in Secrets.
"""
import asyncio
import os
import queue
import threading
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")

# Streamlit Cloud "Secrets" -> environment variables (LLM_PROVIDER, OPENAI_API_KEY, ...)
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:  # no secrets file locally: fine
    pass

from app.agent import run_agent  # noqa: E402
from app.llm import build_llm  # noqa: E402
from app.session import Session  # noqa: E402
from app.tools import ToolError  # noqa: E402

ROOT = Path(__file__).resolve().parent
SUGGESTIONS = [
    "Top 5 products by revenue, as a bar chart",
    "Show monthly revenue as a line chart",
    "Which region has the lowest revenue, and which is its weakest category?",
    "Save a view of revenue by category",
]

ss = st.session_state


def init_state() -> None:
    ss.sess = Session()
    ss.llm, ss.mode = build_llm()
    ss.log = []          # list of turns: {"q": str, "events": [event dicts]}
    ss.q = queue.Queue()
    ss.holder = {"loop": None}
    ss.busy = False
    ss.waiting = None    # pending approval payload
    ss.loaded = set()


if "sess" not in ss:
    init_state()


# ---------------- background agent turn ----------------
def _worker(sess, llm, question, q, holder) -> None:
    """Runs the async agent loop in its own thread/event loop and streams events into a queue."""
    loop = asyncio.new_event_loop()
    holder["loop"] = loop

    async def go() -> None:
        try:
            async for ev in run_agent(sess, question, llm):
                q.put(ev)
        except Exception as e:  # noqa: BLE001
            q.put({"event": "error", "data": {"message": f"{type(e).__name__}: {e}"}})
        finally:
            q.put({"event": "_done", "data": {}})

    try:
        loop.run_until_complete(go())
    finally:
        loop.close()


def start_turn(question: str) -> None:
    ss.log.append({"q": question, "events": []})
    ss.busy = True
    ss.q = queue.Queue()
    threading.Thread(target=_worker, args=(ss.sess, ss.llm, question, ss.q, ss.holder), daemon=True).start()


def drain_events() -> None:
    while True:
        try:
            ev = ss.q.get_nowait()
        except queue.Empty:
            return
        if ev["event"] == "_done":
            ss.busy = False
            ss.waiting = None
        elif ev["event"] == "step":
            continue
        else:
            ss.log[-1]["events"].append(ev)
            if ev["event"] == "approval_required":
                ss.waiting = ev["data"]


def decide(ok: bool) -> None:
    w = ss.waiting
    if not w:
        return
    ss.waiting = None
    ss.log[-1]["events"].append({"event": "_decision", "data": {"id": w["id"], "ok": ok}})
    loop = ss.holder["loop"]
    loop.call_soon_threadsafe(ss.sess.resolve, w["id"], ok)  # thread-safe hand-off to the agent loop


# ---------------- rendering ----------------
def render_chart(c: dict) -> None:
    st.caption(f"**{c['title']}**")
    df = pd.DataFrame({"label": [str(x) for x in c["labels"]], "value": c["values"]})
    tip = ["label", "value"]
    if c["type"] == "pie":
        chart = alt.Chart(df).mark_arc().encode(theta="value:Q", color="label:N", tooltip=tip)
    elif c["type"] == "line":
        chart = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("label:N", sort=None, title=c["x"]), y=alt.Y("value:Q", title=c["y"]), tooltip=tip)
    elif c["type"] == "scatter":
        nums = pd.to_numeric(pd.Series(c["labels"]), errors="coerce")
        if nums.notna().all():
            df["x"] = nums
            chart = alt.Chart(df).mark_circle(size=60).encode(
                x=alt.X("x:Q", title=c["x"]), y=alt.Y("value:Q", title=c["y"]), tooltip=["x", "value"])
        else:
            chart = alt.Chart(df).mark_circle(size=60).encode(
                x=alt.X("label:N", sort=None, title=c["x"]), y=alt.Y("value:Q", title=c["y"]), tooltip=tip)
    else:
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("label:N", sort=None, title=c["x"]), y=alt.Y("value:Q", title=c["y"]), tooltip=tip)
    st.altair_chart(chart)


def render_events(events: list[dict], is_last: bool) -> None:
    decisions = {e["data"]["id"]: e["data"]["ok"] for e in events if e["event"] == "_decision"}
    for ev in events:
        kind, d = ev["event"], ev["data"]
        if kind == "thought":
            st.caption(f"💭 {d['text']}")
        elif kind == "tool_call":
            with st.expander(f"🔧 {d['name']}", expanded=False):
                if d["input"].get("sql"):
                    st.code(d["input"]["sql"], language="sql")
                elif d["input"]:
                    st.json(d["input"])
        elif kind == "tool_result":
            (st.caption if d["ok"] else st.warning)(("✓ " if d["ok"] else "✗ ") + d["preview"][:300])
        elif kind == "chart":
            render_chart(d)
        elif kind == "approval_required":
            st.info(f"**Approval needed:** the agent wants to run `{d['name']}`")
            st.json(d["input"])
            if d["id"] in decisions:
                st.caption("✓ Approved" if decisions[d["id"]] else "✗ Denied")
            elif is_last and ss.waiting and ss.waiting["id"] == d["id"]:
                c1, c2, _ = st.columns([1, 1, 6])
                c1.button("Approve", type="primary", key=f"yes-{d['id']}", on_click=decide, args=(True,))
                c2.button("Deny", key=f"no-{d['id']}", on_click=decide, args=(False,))
        elif kind == "final":
            st.markdown(d["text"])
        elif kind == "error":
            st.error(d["message"])


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📊 Data Analyst Agent")
    st.caption("🟢 live" if ss.mode == "live" else "🟡 demo mode (no API key set)")

    if st.button("Load sample data", disabled=ss.busy):
        if "sales" not in ss.sess.tools.tables:
            ss.sess.tools.load_csv((ROOT / "sample_data" / "sales.csv").read_bytes(), "sales.csv")

    up = st.file_uploader("Upload CSV", type="csv", disabled=ss.busy)
    if up is not None and (up.name, up.size) not in ss.loaded:
        ss.loaded.add((up.name, up.size))
        try:
            ss.sess.tools.load_csv(up.getvalue(), up.name)
        except ToolError as e:
            st.error(str(e))

    if ss.sess.tools.tables:
        st.markdown("**Tables**")
        for name, n in ss.sess.tools.tables.items():
            st.caption(f"📄 {name} ({n} rows)")
        st.markdown("**Try asking**")
        for s in SUGGESTIONS:
            if st.button(s, key=f"sug-{s}", disabled=ss.busy):
                ss.pending_prompt = s

    if st.button("New session"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

# ---------------- main area ----------------
drain_events()

if not ss.log:
    st.info("Load the sample data (or upload a CSV) in the sidebar, then ask a question.")

for i, turn in enumerate(ss.log):
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        render_events(turn["events"], is_last=(i == len(ss.log) - 1))

prompt = st.chat_input("Ask a question about your data…", disabled=ss.busy) or ss.pop("pending_prompt", None)
if prompt and not ss.busy:
    if ss.sess.user_turns >= 40:
        st.error("Message limit reached for this session. Click 'New session'.")
    else:
        ss.sess.user_turns += 1
        start_turn(prompt)
        st.rerun()

# While the agent is working (and not waiting for a click), poll for new events.
if ss.busy and not ss.waiting:
    time.sleep(0.4)
    st.rerun()
