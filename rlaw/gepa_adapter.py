"""GEPA adapter: the system prompt is the policy, execution accuracy is the reward.

GEPA (Agrawal et al., 2025) samples a minibatch, runs the agent with the current
prompt, shows a reflection LM what went wrong (with the gold answer), lets it
rewrite the prompt, keeps the rewrite only if the minibatch score improves, and
keeps a Pareto set of prompts across validation questions.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

from gepa import EvaluationBatch

from .agent import run_agent
from .data import db_path
from .sqlexec import preview, run_sql

COMPONENT = "system_prompt"


class SQLAgentAdapter:
    propose_new_texts = None  # use GEPA's default reflective proposer

    def __init__(self, llm, gold, log_path: str, chat_kwargs=None, root=None):
        self.llm, self.gold, self.log_path = llm, gold, log_path
        self.chat_kwargs, self.root = chat_kwargs, root
        self.pool = ThreadPoolExecutor(32)
        self.n_calls = 0

    def rollout(self, batch, prompt, capture_traces):
        return run_agent(self.llm, batch, self.gold, prompt, n_samples=1, temperature=0.0,
                         chat_kwargs=self.chat_kwargs, root=self.root, pool=self.pool)

    def evaluate(self, batch, candidate, capture_traces=False):
        t0 = time.time()
        trajs = self.rollout(batch, candidate[COMPONENT], capture_traces)
        scores = [1.0 if t["correct"] else 0.0 for t in trajs]
        self.n_calls += len(batch)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({
                "t": time.time(), "prompt_hash": hashlib.sha1(candidate[COMPONENT].encode()).hexdigest()[:10],
                "n": len(batch), "acc": sum(scores) / max(1, len(scores)), "capture": capture_traces,
                "secs": round(time.time() - t0, 1), "cum_rollouts": self.n_calls,
            }) + "\n")
        outputs = [{"qid": t["qid"], "final_sql": t["final_sql"], "correct": t["correct"]} for t in trajs]
        return EvaluationBatch(
            outputs=outputs, scores=scores,
            trajectories=[{"task": task, "traj": tr} for task, tr in zip(batch, trajs)] if capture_traces else None,
        )

    def gold_preview(self, task, traj) -> str:
        return preview(run_sql(db_path(task["db_id"], self.root), task["gold_sql"]), n=5, max_chars=600)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for item, score in zip(eval_batch.trajectories, eval_batch.scores):
            task, tr = item["task"], item["traj"]
            steps = []
            for k, s in enumerate(tr["turns"], 1):
                line = f"Turn {k} [{s['action']}]: {s.get('sql') or s['assistant'][:400]}"
                if s.get("observation"):
                    line += f"\n  -> {s['observation'][:500]}"
                steps.append(line)
            if score >= 1.0:
                fb = "Correct: the final query's result matched the gold result."
            else:
                fb = (
                    "Incorrect.\n"
                    f"Agent's final query ({tr['final_source']}): {tr['final_sql']}\n"
                    f"Agent's final result: {tr['final_preview']}\n"
                    f"Gold query: {task['gold_sql']}\n"
                    f"Gold result: {self.gold_preview(task, tr)}\n"
                    "Explain to yourself which general habit would have produced the gold result, "
                    "not a fact about this one question."
                )
            records.append({
                "Inputs": {"database": task["db_id"], "question": task["question"], "evidence": task["evidence"]},
                "Generated Outputs": "\n".join(steps),
                "Feedback": fb,
            })
        return {COMPONENT: records}


class RemoteSQLAgentAdapter(SQLAgentAdapter):
    """Same adapter, but the 4B runs on Modal (`Agent4B.run`) and this process only orchestrates."""

    def __init__(self, remote_run, log_path: str):
        super().__init__(llm=None, gold=None, log_path=log_path)
        self.remote_run = remote_run

    def rollout(self, batch, prompt, capture_traces):
        return self.remote_run.remote([t["qid"] for t in batch], prompt, with_gold=capture_traces)

    def gold_preview(self, task, traj) -> str:
        return traj.get("gold_preview", "(unavailable)")


def claude_reflection_lm(model: str = "claude-opus-5-5", effort: str = "high", log_path: str | None = None):
    """GEPA's teacher: Claude reads the failures and rewrites the prompt."""
    import anthropic

    client = anthropic.Anthropic()

    def call(prompt):
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        with client.beta.messages.stream(
            model=model,
            max_tokens=32000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort},
            messages=messages,
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise RuntimeError("reflection LM refused")
        text = "".join(b.text for b in msg.content if b.type == "text")
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "model": msg.model, "in": msg.usage.input_tokens,
                                    "out": msg.usage.output_tokens}) + "\n")
        return text

    return call


def open_reflection_lm(remote_generate, log_path: str | None = None):
    """GEPA's teacher served on Modal (no API key needed). `remote_generate` is a Modal method."""

    def call(prompt):
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        r = remote_generate.remote(messages)
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "in": r["in"], "out": r["out"], "text": r["text"]}) + "\n")
        return r["text"]

    return call
