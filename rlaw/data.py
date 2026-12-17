"""BIRD dev set: questions, databases, schema text and the fixed train/test split.

Split (seed 0, by question): 600 questions are a held-out TEST set that every
project reports on; the other 934 are the POOL that GEPA, the router and the
verifier may learn from. `prepare` drops the 2 questions whose gold query fails,
which leaves 599 test and 933 pool questions. Same databases on both sides, like a company asking
new questions of the same warehouse.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import sqlite3
from functools import lru_cache

ROOT = os.environ.get("BIRD_ROOT", "/data/bird")
N_TEST = 600


def questions_path() -> str:
    return f"{ROOT}/questions.json"


def db_path(db_id: str, root: str | None = None) -> str:
    return f"{root or ROOT}/dev_databases/{db_id}/{db_id}.sqlite"


@lru_cache(maxsize=None)
def schema_ddl(db_id: str, root: str | None = None) -> str:
    conn = sqlite3.connect(f"file:{db_path(db_id, root)}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        conn.close()
    return "\n\n".join(r[0].strip() for r in rows)


def assign_splits(raw: list[dict], seed: int = 0, n_test: int = N_TEST) -> list[dict]:
    idx = list(range(len(raw)))
    random.Random(seed).shuffle(idx)
    test = set(idx[:n_test])
    out = []
    for i, q in enumerate(raw):
        out.append(
            {
                "qid": int(q.get("question_id", i)),
                "db_id": q["db_id"],
                "question": q["question"],
                "evidence": q.get("evidence", "") or "",
                "gold_sql": q["SQL"],
                "difficulty": q.get("difficulty", "unknown"),
                "split": "test" if i in test else "pool",
            }
        )
    return out


def save_gold(gold: dict, path: str) -> None:
    """Gold result rows per question id, as gzipped JSON (rows are tuples in memory, lists on disk)."""
    with gzip.open(path, "wt") as f:
        json.dump({str(q): [list(r) for r in rows] for q, rows in gold.items()}, f)


def load_gold(path: str) -> dict:
    with gzip.open(path, "rt") as f:
        return {int(q): [tuple(r) for r in rows] for q, rows in json.load(f).items()}


def load_questions(split: str | None = None) -> list[dict]:
    qs = json.load(open(questions_path()))
    return [q for q in qs if split in (None, "all") or q["split"] == split]
