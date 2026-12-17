"""Read-only, time-limited SQLite execution and BIRD-style result matching.

Every query the agent writes runs through `run_sql`: the database is opened with
`mode=ro` (no writes possible), a progress handler aborts anything that runs past
the deadline, and results are capped so one runaway query cannot eat memory.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field

MAX_ROWS = 100_000


@dataclass
class QueryResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    cols: list[str] = field(default_factory=list)
    error: str | None = None
    truncated: bool = False
    elapsed: float = 0.0


def run_sql(db_path: str, sql: str, timeout: float = 30.0, max_rows: int = MAX_ROWS) -> QueryResult:
    t0 = time.monotonic()
    if not sql or not sql.strip():
        return QueryResult(False, error="EmptyQuery: no SQL was given")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = t0 + timeout
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in (cur.description or [])]
        truncated = len(rows) > max_rows
        return QueryResult(True, [tuple(r) for r in rows[:max_rows]], cols, None, truncated, time.monotonic() - t0)
    except sqlite3.OperationalError as e:
        msg = "Timeout: query ran longer than %.0fs" % timeout if "interrupted" in str(e) else f"OperationalError: {e}"
        return QueryResult(False, error=msg, elapsed=time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001 - any failure is feedback for the agent, never a crash
        return QueryResult(False, error=f"{type(e).__name__}: {e}", elapsed=time.monotonic() - t0)
    finally:
        conn.close()


def results_match(pred: QueryResult, gold_rows: list[tuple]) -> bool:
    """BIRD's execution-accuracy rule: same set of rows, order ignored."""
    if not pred.ok:
        return False
    return set(pred.rows) == set(map(tuple, gold_rows))


def _cell(v, width: int = 80) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= width else s[: width - 3] + "..."


def preview(res: QueryResult, n: int = 10, max_chars: int = 2000) -> str:
    """What the agent sees after running a query."""
    if not res.ok:
        return f"ERROR: {res.error}"
    total = f"{len(res.rows)}{'+' if res.truncated else ''}"
    lines = [f"{total} row(s). Columns: {', '.join(res.cols)}"]
    for r in res.rows[:n]:
        lines.append(" | ".join(_cell(v) for v in r))
    if len(res.rows) > n:
        lines.append(f"... ({len(res.rows) - n} more rows)")
    out = "\n".join(lines)
    return out if len(out) <= max_chars else out[: max_chars - 15] + "\n...(truncated)"
