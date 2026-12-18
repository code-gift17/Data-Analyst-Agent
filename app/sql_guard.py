"""Guardrails for model-generated SQL.

The model is never trusted: every query is validated here AND executed on a
DuckDB connection with external access disabled, so even a bypass of this
check cannot read files from disk or the network.
"""
import re

MAX_SQL_LENGTH = 4000

FORBIDDEN = {
    "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "attach", "detach", "copy", "export", "import", "pragma", "install", "load",
    "call", "set", "reset", "vacuum", "checkpoint", "grant", "revoke", "merge",
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_text", "read_blob", "glob", "parquet_scan", "csv_scan", "sniff_csv",
    "httpfs", "getenv", "current_setting",
}


class SQLRejected(ValueError):
    """Raised when a query violates a guardrail."""


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _strip_string_literals(sql: str) -> str:
    # Remove '...' literals so words inside strings don't trigger the keyword check.
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_select(sql: str) -> str:
    """Return a cleaned single SELECT/WITH statement or raise SQLRejected."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLRejected("SQL is empty.")
    if len(sql) > MAX_SQL_LENGTH:
        raise SQLRejected(f"SQL is too long (max {MAX_SQL_LENGTH} characters).")

    cleaned = _strip_comments(sql).strip().rstrip(";").strip()
    probe = _strip_string_literals(cleaned)

    if ";" in probe:
        raise SQLRejected("Only one statement is allowed.")
    if not re.match(r"(?is)^\s*(select|with)\b", probe):
        raise SQLRejected("Only SELECT queries (optionally starting with WITH) are allowed.")

    words = set(re.findall(r"[a-z_]+", probe.lower()))
    bad = sorted(words & FORBIDDEN)
    if bad:
        raise SQLRejected(f"Query uses forbidden keyword(s): {', '.join(bad)}. The database is read-only.")
    return cleaned
