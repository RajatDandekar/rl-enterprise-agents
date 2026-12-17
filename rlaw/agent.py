"""The frozen SQL-analyst agent, run many conversations at once on vLLM.

Every turn the model takes exactly one action:
    <sql>...</sql>      run an exploratory query and read the result
    <final>...</final>  submit the answer query
The protocol lives in the user message and never changes; the only text the
optimizers touch is the system prompt (the agent's "strategy").
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from .data import db_path, schema_ddl
from .sqlexec import preview, results_match, run_sql

MAX_TURNS = 6
MAX_PROMPT_TOKENS = 30_000

SEED_SYSTEM_PROMPT = (
    "You are a careful data analyst who answers business questions by writing SQLite queries. "
    "Explore the database when you are unsure about tables, columns or value formats, "
    "then submit one final SQL query that answers exactly what was asked."
)

USER_TEMPLATE = """Database: {db_id}

Schema:
{ddl}

Question: {question}
Evidence (hints from a domain expert): {evidence}

How to respond. Every turn, take exactly one action:
- Run an exploratory query and see up to 10 rows of its result: <sql>YOUR QUERY</sql>
- Submit your final answer: <final>YOUR QUERY</final>
{protocol_hint}You have at most {max_turns} turns. Your final query's result is compared with the correct result (row order is ignored, column names are ignored), so return exactly the values that were asked for."""

_TAG = re.compile(r"<(final|sql)>(.*?)</\1>", re.S | re.I)
_FENCE = re.compile(r"^```(?:sql|sqlite)?\s*|\s*```$", re.I)


def parse_action(text: str) -> tuple[str | None, str | None]:
    """Return ("final"|"sql", query) for the first complete action, else (None, None).

    A <final> anywhere wins over an exploratory <sql>, so an agent that explores
    and answers in one message is graded on its answer.
    """
    matches = _TAG.findall(text or "")
    if not matches:
        return None, None
    finals = [m for m in matches if m[0].lower() == "final"]
    kind, body = finals[0] if finals else matches[0]
    return kind.lower(), _FENCE.sub("", body.strip()).strip()


PROTOCOL_HINT = ("Put the SQL query itself inside <final>, never the value it returned. The harness runs your final query; "
                 "if it cannot run, you will see the error and may fix it.\n")


def _nudge(turn: int, max_turns: int = MAX_TURNS) -> str:
    return "\nYou have one turn left: reply with <final>...</final> now." if turn == max_turns - 2 else ""


def build_messages(task: dict, system_prompt: str, root: str | None = None, max_turns: int = MAX_TURNS,
                   protocol_hint: bool = True, extra_context: str = "") -> list[dict]:
    user = USER_TEMPLATE.format(
        db_id=task["db_id"],
        ddl=schema_ddl(task["db_id"], root),
        question=task["question"],
        evidence=task["evidence"] or "(none)",
        max_turns=max_turns,
        protocol_hint=PROTOCOL_HINT if protocol_hint else "",
    )
    if extra_context:
        user = extra_context.rstrip() + "\n\n" + user
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def run_agent(
    llm,
    tasks: list[dict],
    gold: dict[int, list[tuple]],
    system_prompt: str,
    n_samples: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 0,
    chat_kwargs: dict | None = None,
    root: str | None = None,
    pool: ThreadPoolExecutor | None = None,
    max_turns: int = MAX_TURNS,
    validate_final: bool = True,
    protocol_hint: bool = True,
    extra_context: dict | None = None,
    lora=None,
) -> list[dict]:
    """Run every (task, sample) conversation to completion and grade it.

    Returns one trajectory dict per (task, sample) in task-major order.
    """
    from vllm import SamplingParams

    pool = pool or ThreadPoolExecutor(32)
    tok = llm.get_tokenizer()
    trajs, convs = [], []
    for t in tasks:
        for s in range(n_samples):
            trajs.append(
                {
                    "qid": t["qid"], "sample": s, "db_id": t["db_id"], "turns": [],
                    "final_sql": None, "final_source": None, "prompt_tokens": 0, "completion_tokens": 0,
                }
            )
            convs.append(build_messages(t, system_prompt, root, max_turns, protocol_hint,
                                        (extra_context or {}).get(t["qid"], "")))
    task_of = [t for t in tasks for _ in range(n_samples)]
    active = list(range(len(convs)))

    for turn in range(max_turns):
        if not active:
            break
        fits = []
        for i in active:
            n_tok = len(tok.apply_chat_template(convs[i], tokenize=True, add_generation_prompt=True, **(chat_kwargs or {})))
            if n_tok > MAX_PROMPT_TOKENS:
                trajs[i]["turns"].append({"assistant": "", "action": "context_overflow"})
            else:
                fits.append(i)
        active = fits
        params = [
            SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                           max_tokens=max_tokens, seed=seed * 1_000_003 + i * 101 + turn)
            for i in active
        ]
        outs = llm.chat([convs[i] for i in active], params, use_tqdm=False, chat_template_kwargs=chat_kwargs,
                        **({"lora_request": lora} if lora is not None else {}))
        to_run, still = [], []
        for i, out in zip(active, outs):
            text = out.outputs[0].text
            trajs[i]["prompt_tokens"] += len(out.prompt_token_ids)
            trajs[i]["completion_tokens"] += len(out.outputs[0].token_ids)
            convs[i].append({"role": "assistant", "content": text})
            kind, sql = parse_action(text)
            trajs[i]["turns"].append({"assistant": text, "action": kind or "format_error", "sql": sql})
            if kind in ("sql", "final"):
                to_run.append(i)
            else:
                convs[i].append({"role": "user", "content": "Format error: reply with exactly one <sql>...</sql> or <final>...</final>." + _nudge(turn, max_turns)})
                still.append(i)
        results = pool.map(lambda i: run_sql(db_path(task_of[i]["db_id"], root), trajs[i]["turns"][-1]["sql"]), to_run)
        for i, res in zip(to_run, results):
            step, obs = trajs[i]["turns"][-1], preview(res)
            step["observation"] = obs
            if step["action"] == "final":
                trajs[i]["final_sql"], trajs[i]["final_source"] = step["sql"], "final"
                if res.ok or not validate_final or turn == max_turns - 1:
                    continue  # done: graded below
                step["action"] = "final_rejected"
                convs[i].append({"role": "user", "content": (
                    f"Your final query could not run:\n{obs}\n"
                    "Put a runnable SQLite query inside <final>, not the value it returns. Fix it and submit again." + _nudge(turn, max_turns))})
            else:
                convs[i].append({"role": "user", "content": f"Result:\n{obs}" + _nudge(turn, max_turns)})
            still.append(i)
        active = sorted(still)

    # Anyone who never submitted is graded on the last query they ran.
    for tr in trajs:
        if tr["final_sql"] is None:
            ran = [s["sql"] for s in tr["turns"] if s.get("action") == "sql" and s.get("sql")]
            if ran:
                tr["final_sql"], tr["final_source"] = ran[-1], "fallback_last_sql"

    finals = list(pool.map(lambda tr: run_sql(db_path(tr["db_id"], root), tr["final_sql"] or ""), trajs))
    for tr, res in zip(trajs, finals):
        tr["correct"] = bool(results_match(res, gold[tr["qid"]]))
        tr["final_ok"] = res.ok
        tr["final_preview"] = preview(res, n=5, max_chars=800)
        tr["result_key"] = result_key(res)
        tr["n_turns"] = len(tr["turns"])
    return trajs


def result_key(res) -> str | None:
    """Canonical, order-free fingerprint of a result, used for majority voting."""
    if not res.ok:
        return None
    import hashlib

    rows = sorted(set(res.rows), key=repr)
    return hashlib.sha1(repr(rows).encode()).hexdigest()[:16]
