"""Tools the agent can call. Each session gets its own isolated in-memory DuckDB."""
import io
import json
import re
import threading
from typing import Any

import duckdb
import pandas as pd

from .sql_guard import SQLRejected, validate_select

MAX_RESULT_ROWS = 200
QUERY_TIMEOUT_S = 10
MAX_UPLOAD_ROWS = 200_000
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")

# Tools in this set pause the agent until the human clicks Approve/Deny.
APPROVAL_REQUIRED = {"save_view"}


class ToolError(Exception):
    """A recoverable error; the message is shown to the model so it can fix its call."""


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "list_tables",
        "description": "List all tables/views available in the database with row counts.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_table",
        "description": "Get columns, types, row count and 5 sample rows for a table. Always call this before writing SQL against a table.",
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string"}},
            "required": ["table"],
        },
    },
    {
        "name": "run_sql",
        "description": "Run a read-only DuckDB SQL SELECT query. Results are capped at 200 rows, so aggregate in SQL instead of pulling raw rows.",
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SELECT or WITH query."}},
            "required": ["sql"],
        },
    },
    {
        "name": "make_chart",
        "description": "Render a chart for the user from a SQL query. The query must return the x and y columns.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "chart_type": {"type": "string", "enum": ["bar", "line", "pie", "scatter"]},
                "sql": {"type": "string"},
                "x": {"type": "string", "description": "Column name for labels / x axis."},
                "y": {"type": "string", "description": "Numeric column name for values / y axis."},
            },
            "required": ["title", "chart_type", "sql", "x", "y"],
        },
    },
    {
        "name": "save_view",
        "description": "Save a SELECT query as a named view so it can be reused later. REQUIRES HUMAN APPROVAL; the user may deny it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "snake_case view name"},
                "sql": {"type": "string"},
            },
            "required": ["name", "sql"],
        },
    },
]


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            return None
        return v
    return str(v)


class DataTools:
    def __init__(self) -> None:
        self.con = duckdb.connect(":memory:")
        # Cuts off file/network access from SQL, even if the guard is bypassed.
        self.con.execute("SET enable_external_access=false")
        self.con.execute("SET lock_configuration=true")
        self.tables: dict[str, int] = {}
        self._lock = threading.Lock()

    # ---------- data loading (called by the API, not by the model) ----------
    def load_csv(self, raw: bytes, filename: str) -> dict:
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"Could not parse CSV: {e}") from e
        if df.empty:
            raise ToolError("CSV has no rows.")
        if len(df) > MAX_UPLOAD_ROWS:
            raise ToolError(f"CSV too large ({len(df)} rows, max {MAX_UPLOAD_ROWS}).")
        df.columns = [re.sub(r"\W+", "_", str(c)).strip("_").lower() or f"col_{i}" for i, c in enumerate(df.columns)]
        base = re.sub(r"\W+", "_", filename.rsplit(".", 1)[0]).strip("_").lower() or "data"
        if base[0].isdigit():
            base = "t_" + base
        name, i = base[:40], 2
        while name in self.tables:
            name, i = f"{base[:36]}_{i}", i + 1
        with self._lock:
            self.con.register("_incoming", df)
            self.con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _incoming')
            self.con.unregister("_incoming")
        self.tables[name] = len(df)
        return {"table": name, "rows": len(df), "columns": list(df.columns)}

    # ---------- tools exposed to the model ----------
    def execute(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            raise ToolError(f"Unknown tool '{name}'.")
        try:
            return fn(**args)
        except TypeError as e:
            raise ToolError(f"Bad arguments for {name}: {e}") from e

    def tool_list_tables(self) -> dict:
        rows = self.con.execute(
            "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema='main' ORDER BY 1"
        ).fetchall()
        out = []
        for tname, ttype in rows:
            n = self.con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
            out.append({"table": tname, "type": ttype, "rows": n})
        if not out:
            return {"tables": [], "note": "No data loaded yet. Ask the user to upload a CSV."}
        return {"tables": out}

    def tool_describe_table(self, table: str) -> dict:
        if not IDENT_RE.match(table or ""):
            raise ToolError("Invalid table name.")
        try:
            cols = self.con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema='main' AND table_name=? ORDER BY ordinal_position",
                [table],
            ).fetchall()
            if not cols:
                raise ToolError(f"Table '{table}' not found. Call list_tables.")
            n = self.con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            cur = self.con.execute(f'SELECT * FROM "{table}" LIMIT 5')
            names = [d[0] for d in cur.description]
            sample = [dict(zip(names, map(_jsonable, r))) for r in cur.fetchall()]
        except duckdb.Error as e:
            raise ToolError(str(e)) from e
        return {"table": table, "rows": n, "columns": [{"name": c, "type": t} for c, t in cols], "sample": sample}

    def _query(self, sql: str, limit: int = MAX_RESULT_ROWS) -> tuple[list[str], list[list]]:
        clean = validate_select(sql)
        wrapped = f"SELECT * FROM ({clean}) AS _q LIMIT {limit + 1}"
        timer = threading.Timer(QUERY_TIMEOUT_S, self.con.interrupt)
        timer.start()
        try:
            with self._lock:
                cur = self.con.execute(wrapped)
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
        except duckdb.InterruptException as e:
            raise ToolError(f"Query exceeded {QUERY_TIMEOUT_S}s and was cancelled. Simplify it.") from e
        except duckdb.Error as e:
            raise ToolError(f"SQL error: {e}") from e
        except SQLRejected as e:
            raise ToolError(str(e)) from e
        finally:
            timer.cancel()
        return cols, [[_jsonable(v) for v in r] for r in rows]

    def tool_run_sql(self, sql: str) -> dict:
        try:
            cols, rows = self._query(sql)
        except SQLRejected as e:
            raise ToolError(str(e)) from e
        truncated = len(rows) > MAX_RESULT_ROWS
        rows = rows[:MAX_RESULT_ROWS]
        return {"columns": cols, "rows": rows, "row_count": len(rows), "truncated": truncated}

    def tool_make_chart(self, title: str, chart_type: str, sql: str, x: str, y: str) -> dict:
        if chart_type not in {"bar", "line", "pie", "scatter"}:
            raise ToolError("chart_type must be one of bar, line, pie, scatter.")
        try:
            cols, rows = self._query(sql, limit=500)
        except SQLRejected as e:
            raise ToolError(str(e)) from e
        for c in (x, y):
            if c not in cols:
                raise ToolError(f"Column '{c}' not in query result. Available: {cols}")
        xi, yi = cols.index(x), cols.index(y)
        labels = [r[xi] for r in rows]
        values = [r[yi] for r in rows]
        if not all(isinstance(v, (int, float)) or v is None for v in values):
            raise ToolError(f"Column '{y}' must be numeric.")
        return {
            "chart": {"title": title, "type": chart_type, "x": x, "y": y, "labels": labels, "values": values},
            "message": f"Chart '{title}' rendered for the user with {len(rows)} points.",
        }

    def tool_save_view(self, name: str, sql: str) -> dict:
        if not IDENT_RE.match(name or ""):
            raise ToolError("View name must be snake_case letters/digits/underscore, max 41 chars.")
        if name in self.tables:
            raise ToolError(f"'{name}' is an uploaded table and cannot be overwritten.")
        try:
            clean = validate_select(sql)
            with self._lock:
                self.con.execute(f'CREATE OR REPLACE VIEW "{name}" AS {clean}')
        except SQLRejected as e:
            raise ToolError(str(e)) from e
        except duckdb.Error as e:
            raise ToolError(f"SQL error: {e}") from e
        return {"saved": name}


def result_for_model(result: dict, limit: int = 6000) -> str:
    """Serialize a tool result for the LLM; charts are summarised, long output truncated."""
    if "chart" in result:
        result = {"message": result["message"]}
    text = json.dumps(result, default=str)
    return text if len(text) <= limit else text[:limit] + "... [truncated; aggregate in SQL]"
