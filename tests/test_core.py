import sqlite3

import pytest

from rlaw.agent import parse_action
from rlaw.sqlexec import preview, results_match, run_sql


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "t.sqlite"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE s (id INTEGER, name TEXT, amt REAL)")
    c.executemany("INSERT INTO s VALUES (?,?,?)", [(1, "a", 1.5), (2, "b", None), (3, "c", 3.0)])
    c.commit(); c.close()
    return str(p)


def test_parse_prefers_final():
    assert parse_action("<sql>SELECT 1</sql> then <final>SELECT 2</final>") == ("final", "SELECT 2")


def test_parse_strips_fences_and_case():
    assert parse_action("<FINAL>```sql\nSELECT 1\n```</FINAL>") == ("final", "SELECT 1")


def test_parse_none():
    assert parse_action("I think the answer is 3") == (None, None)


def test_read_only(db):
    r = run_sql(db, "DELETE FROM s")
    assert not r.ok and "readonly" in r.error.lower()


def test_timeout(db):
    r = run_sql(db, "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x) SELECT count(*) FROM x", timeout=0.5)
    assert not r.ok and r.error.startswith("Timeout")


def test_match_ignores_order_and_names(db):
    r = run_sql(db, "SELECT name AS x FROM s ORDER BY id DESC")
    assert results_match(r, [("a",), ("b",), ("c",)])
    assert not results_match(r, [("a",), ("b",)])


def test_error_is_feedback(db):
    r = run_sql(db, "SELECT nope FROM s")
    assert preview(r).startswith("ERROR: OperationalError")


def test_linucb_learns_context_dependent_arm():
    import numpy as np
    from rlaw.router import run_bandit
    rng = np.random.default_rng(0)
    X = np.c_[rng.integers(0, 2, 2000), np.ones(2000)].astype(float)
    R = np.stack([X[:, 0], 1 - X[:, 0]], 1) + rng.normal(0, 0.1, (2000, 2))  # arm 0 good iff x0=1
    Xt = np.array([[1.0, 1.0], [0.0, 1.0]])
    choices, online = run_bandit(X, R, Xt, seed=0)
    assert list(choices) == [0, 1]
    assert online[-500:].mean() > 0.9
